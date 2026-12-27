"""Fast inference-only segmentation refinement. Tune mode, probability threshold and
component filtering on validation patients only; report the prior official test
cohort as a development benchmark. Reuses the exact trained V2 weights."""
import argparse,json,hashlib,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from brain_mri import SEG_SIZE
from brain_mri.imaging import preprocess,restore_mask
from brain_mri.data import read_manifest
from brain_mri.refine import tta_transforms,apply_transform,refine_mask

def float32_clone(base):
    config=json.loads(base.to_json())
    def visit(o):
        if isinstance(o,dict):
            if o.get("class_name")=="DTypePolicy" and o.get("config",{}).get("name")=="mixed_float16":o["config"]["name"]="float32"
            for v in o.values():visit(v)
        elif isinstance(o,list):
            for v in o:visit(v)
    visit(config);model=keras.models.model_from_json(json.dumps(config));model.set_weights(base.get_weights());return model

def cache_predictions(model,rows,transforms,batch,cache,tag):
    files={t:cache/f"{tag}_{t}.npy" for t in transforms}
    if all(p.is_file() for p in files.values()):
        return {t:np.load(p,mmap_mode="r") for t,p in files.items()}
    out={t:np.lib.format.open_memmap(str(f)+".partial",mode="w+",dtype=np.float32,shape=(len(rows),SEG_SIZE,SEG_SIZE,1)) for t,f in files.items()}
    @tf.function(input_signature=[tf.TensorSpec((None,SEG_SIZE,SEG_SIZE,1),tf.float32)],reduce_retracing=True)
    def infer(x):return model(x,training=False)
    for i in range(0,len(rows),batch):
        xs=[]
        for row in rows[i:i+batch]:
            with Image.open(row["image"]) as im: image,_=preprocess(im,SEG_SIZE,True)
            xs.append(image)
        x=np.asarray(xs,dtype=np.float32)
        for t in transforms:
            pred=infer(apply_transform(x,t)).numpy()
            out[t][i:i+len(x)]=apply_transform(pred,t)
        if i%(batch*5)==0:print(tag,"predictions",min(len(rows),i+len(x)),"/",len(rows),flush=True)
    for t,f in files.items():out[t].flush();del out[t];Path(str(f)+".partial").replace(f)
    return {t:np.load(p,mmap_mode="r") for t,p in files.items()}

def native_info(rows):
    result=[]
    for r in rows:
        with Image.open(r["image"]) as im:_,geo=preprocess(im,SEG_SIZE,True)
        with Image.open(r["mask"]) as im:y=np.asarray(im.convert("L"))>0
        result.append((geo,y,r["patient_id"],r["label"]))
    return result

def native_probability(p,geo):
    left,top,rw,rh,w,h=geo
    a=np.asarray(p,dtype=np.float32).squeeze()[top:top+rh,left:left+rw]
    return np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.BILINEAR))

def score_masks(prob,info,threshold,policy):
    ds=[];js=[];groups=defaultdict(list);classes=defaultdict(list)
    for q,(geo,y,pid,label) in zip(prob,info):
        m=refine_mask(q>=threshold,policy)
        inter=int(np.logical_and(m,y).sum());total=int(m.sum()+y.sum());union=int(np.logical_or(m,y).sum())
        d=2*inter/total if total else 1.;j=inter/union if union else 1.
        ds.append(d);js.append(j);groups[pid].append(d);classes[label].append(d)
    return {"dice":float(np.mean(ds)),"iou":float(np.mean(js)),"patient_macro_dice":float(np.mean([np.mean(v) for v in groups.values()])),
            "dice_by_class":{k:float(np.mean(v)) for k,v in classes.items()},"n_test":len(info),"patients_test":len(groups)}

def native_ensemble(cache,info,mode):
    ts=tta_transforms(mode);result=[]
    for i,(geo,_,_,_) in enumerate(info):
        q=sum(np.asarray(cache[t][i],np.float32) for t in ts)/len(ts)
        result.append(native_probability(q,geo))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,default=Path("data/segmentation/manifest.csv"));p.add_argument("--base",type=Path,required=True);p.add_argument("--metrics",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("v3_segmentation"));p.add_argument("--batch",type=int,default=8);p.add_argument("--quick",action="store_true",help="Only identity/horizontal augmentation; faster CPU evaluation.");p.add_argument("--float32-clone",action="store_true",help="Experimental: change mixed-float16 layers to float32. This can materially change predictions; prefer original precision on GPU.");a=p.parse_args()
    start=time.monotonic();a.out.mkdir(exist_ok=True,parents=True);cache=a.out/"cache";cache.mkdir(exist_ok=True)
    rows=read_manifest(a.manifest,True);sha=hashlib.sha256(a.manifest.read_bytes()).hexdigest();old=json.loads(a.metrics.read_text())
    if sha!=old.get("manifest_sha256"): raise ValueError(f"Manifest hash differs from original: {sha} vs {old.get('manifest_sha256')}. Refuse false matched comparison.")
    m0=keras.models.load_model(a.base,compile=False);m=float32_clone(m0) if a.float32_clone else m0;del m0
    precision="float32_clone" if a.float32_clone else "original_precision"
    tag=sha[:10]+hashlib.sha256(a.base.read_bytes()).hexdigest()[:10]+"_"+precision
    modes=("identity","hflip") if a.quick else ("identity","hflip","vflip","flip4")
    transforms=tuple(dict.fromkeys(t for mode in modes for t in tta_transforms(mode)))
    print("Validation prediction on",len(rows["val"]),"patient-disjoint slices",transforms,flush=True)
    vp=cache_predictions(m,rows["val"],transforms,a.batch,cache,tag+"_val")
    info=native_info(rows["val"]); trials=[]
    for mode in modes:
        q=native_ensemble(vp,info,mode)
        for t in (.35,.40,.45,.50,.55,.60,.65):
            s=score_masks(q,info,t,"none")
            trials.append({"mode":mode,"threshold":t,"postprocess":"none",**s})
        print("Validation threshold trials complete:",mode,flush=True)
        del q
    # Evaluate component filtering at top three combinations, not on held-out patients.
    key=lambda x:(x["patient_macro_dice"],x["dice"])
    selected=sorted(trials,key=key,reverse=True)[:3]
    for cand in selected:
        q=native_ensemble(vp,info,cand["mode"])
        for policy in ("small_02","small_05","largest","fill","small_02_fill"):
            s=score_masks(q,info,cand["threshold"],policy)
            trials.append({"mode":cand["mode"],"threshold":cand["threshold"],"postprocess":policy,**s})
        del q
    best=max(trials,key=key);print("Locked validation selection",best,flush=True)
    del info,vp
    test_ts=tuple(dict.fromkeys((*tta_transforms(best["mode"]),*tta_transforms("hflip"))))
    print("Evaluating locked selection on",len(rows["test"]),"previously inspected official test slices",flush=True)
    tp=cache_predictions(m,rows["test"],test_ts,a.batch,cache,tag+"_test")
    info=native_info(rows["test"])
    q=native_ensemble(tp,info,best["mode"]);results=score_masks(q,info,best["threshold"],best["postprocess"]);del q
    baseline=score_masks(native_ensemble(tp,info,"hflip"),info,float(old["threshold"]),"none")
    metrics={**old,**results,"model":"EfficientNetB0 attention U-Net + validation-selected mask refinement",
             "input_size":SEG_SIZE,"threshold":best["threshold"],"tta_mode":best["mode"],"tta_hflip":best["mode"]=="hflip",
             "postprocess":best["postprocess"],"validation_dice":best["dice"],"validation_patient_macro_dice":best["patient_macro_dice"],
             "old_recomputed_same_precision":baseline,"precision":precision,"refinement_trials":trials,"manifest_sha256":sha,"development_benchmark":True,
             "elapsed_seconds":time.monotonic()-start,"weight_training":f"Original V2 weights retained; {precision}, TTA/threshold/morphology selected on validation only."}
    m.save(a.out/"segmentation_model.keras");(a.out/"segmentation_metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:v for k,v in metrics.items() if k not in ("history","refinement_trials")},indent=2),flush=True)
if __name__=="__main__":main()

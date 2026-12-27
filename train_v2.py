"""Resumable GPU training. The persistent output directory contains per-phase backups,
best checkpoints, manifests, histories, and final verified held-out metrics.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from scipy.optimize import minimize_scalar
from scipy.special import softmax,logsumexp
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,log_loss
from sklearn.utils.class_weight import compute_class_weight
from brain_mri import CLASSES,CLF_SIZE,SEG_SIZE
from brain_mri.data import read_manifest
from brain_mri.cached_data import cache_rows,dataset
from brain_mri.models import bce_dice,hard_dice,hard_iou
from brain_mri.models_v2 import classifier_v2,segmenter_v2,unfreeze
from brain_mri.imaging import preprocess,restore_mask
from PIL import Image

def atomic_json(p,obj):
    tmp=p.with_name(p.name+".tmp"); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(p)

def histories(path):
    hist={}
    if not path.exists(): return hist
    with path.open() as f:
        data={int(r["epoch"]):r for r in csv.DictReader(f)}
    for _,r in sorted(data.items()):
        for k,v in r.items():
            if k!="epoch" and v and v!="nan":
                try: hist.setdefault(k,[]).append(float(v))
                except ValueError: pass
    return hist

def phase(model,root,train,val,epochs,monitor,mode,class_weight=None):
    root.mkdir(parents=True,exist_ok=True); best=root/"best.keras"; done=root/"complete.json"
    csvpath=root/"history.csv"
    if done.exists() and best.exists():
        print("Completed phase found:",root.name,flush=True)
        return keras.models.load_model(best,compile=False),histories(csvpath)
    h=histories(csvpath); vals=h.get(monitor,[])
    prev=(min(vals) if mode=="min" else max(vals)) if vals and best.exists() else None
    callbacks=[
      keras.callbacks.ModelCheckpoint(str(best),monitor=monitor,mode=mode,save_best_only=True,initial_value_threshold=prev),
      keras.callbacks.CSVLogger(str(csvpath),append=True),
      keras.callbacks.ReduceLROnPlateau(monitor=monitor,mode=mode,patience=2,factor=.5,min_lr=1e-7),
      keras.callbacks.BackupAndRestore(backup_dir=str(root/"resume"),delete_checkpoint=False,double_checkpoint=True),
      keras.callbacks.EarlyStopping(monitor=monitor,mode=mode,patience=6,restore_best_weights=False)
    ]
    model.fit(train,validation_data=val,epochs=epochs,callbacks=callbacks,class_weight=class_weight,verbose=2)
    if not best.exists(): raise RuntimeError("No valid best checkpoint was saved.")
    atomic_json(done,{"completed":True,"requested_epochs":epochs})
    return keras.models.load_model(best,compile=False),histories(csvpath)

def compile_model(m,seg,lr):
    if seg:
        m.compile(optimizer=keras.optimizers.Adam(lr,clipnorm=1),loss=bce_dice,metrics=[hard_dice,hard_iou])
    else:
        m.compile(optimizer=keras.optimizers.Adam(lr,clipnorm=1),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])

def logits(model,ds,flip=False):
    res=[]
    for x,_ in ds:
        z=model(x,training=False)
        if flip:z=(z+model(tf.reverse(x,axis=[2]),training=False))/2
        res.append(z.numpy())
    return np.concatenate(res)

def fit_temperature(z,y):
    def loss(t):
        q=z/t; return float(np.mean(logsumexp(q,axis=1)-q[np.arange(len(q)),y]))
    t=float(minimize_scalar(loss,bounds=(.25,6),method="bounded").x)
    return loss(t),t

def seg_prob(model,ds,flip=False):
    res=[]
    for x,_ in ds:
        p=model(x,training=False)
        if flip: p=(p+tf.reverse(model(tf.reverse(x,axis=[2]),training=False),axis=[2]))/2
        res.append(p.numpy())
    return np.concatenate(res)

def mask_truth(r):
    with Image.open(r["image"]) as im: _,geo=preprocess(im,SEG_SIZE,True)
    with Image.open(r["mask"]) as im: y=np.asarray(im.convert("L"))>0
    return geo,y

def dice_iou(m,y):
    inter=np.logical_and(m,y).sum(); total=m.sum()+y.sum(); union=np.logical_or(m,y).sum()
    return (float(2*inter/total) if total else 1.,float(inter/union) if union else 1.)

def run_task(a,seg):
    name="segmentation" if seg else "classification"; manifest=a.segmentation_manifest if seg else a.classification_manifest
    root=a.artifacts/"checkpoints"/name; root.mkdir(parents=True,exist_ok=True)
    # No accidental overwrite/resume with incompatible data or options.
    conf={"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),"head_epochs":a.seg_head_epochs if seg else a.clf_head_epochs,
          "fine_epochs":a.seg_fine_epochs if seg else a.clf_fine_epochs,"batch":a.seg_batch if seg else a.clf_batch,
          "mixed_precision":a.mixed_precision,"architecture":"v2","pretrained":not a.no_pretrained}
    p=root/"config.json"
    if p.exists() and json.loads(p.read_text())!=conf: raise ValueError("Resume settings changed. Choose a new --artifacts directory.")
    atomic_json(p,conf)
    final=a.artifacts/f"{name}_model.keras"; metrics=a.artifacts/f"{name}_metrics.json"
    if final.exists() and metrics.exists() and json.loads(metrics.read_text()).get("manifest_sha256")==conf["manifest_sha256"]:
        print("Final artifacts already exist, skipping",name,flush=True); return
    rows=read_manifest(manifest,seg); print("Caching compact images for",name,flush=True)
    arrays={s:cache_rows(rr,seg) for s,rr in rows.items()}
    ds={s:dataset(x,conf["batch"],seg,train=(s=="train")) for s,x in arrays.items()}
    cw=None
    if not seg: cw=dict(enumerate(compute_class_weight("balanced",classes=np.arange(4),y=arrays["train"][1]).tolist()))
    monitor="val_hard_dice" if seg else "val_loss"; mode="max" if seg else "min"
    builder=segmenter_v2 if seg else classifier_v2
    model=builder(not a.no_pretrained)
    if a.no_pretrained: unfreeze(model)
    compile_model(model,seg,3e-4)
    head,h1=phase(model,root/"head",ds["train"],ds["val"],conf["head_epochs"],monitor,mode,cw)
    unfreeze(head,last=110 if not seg else 110); compile_model(head,seg,2e-5 if not seg else 6e-5)
    fine,h2=phase(head,root/"fine",ds["train"],ds["val"],conf["fine_epochs"],monitor,mode,cw)
    head=keras.models.load_model(root/"head"/"best.keras",compile=False)
    candidates=[("head",head),("fine",fine)]
    if not seg:
        val_y=arrays["val"][1]; options=[]
        for label,m in candidates:
            for flip in (False,True):
                z=logits(m,ds["val"],flip); loss,t=fit_temperature(z,val_y); options.append((loss,label,flip,t))
        val_loss,chosen,flip,temp=min(options,key=lambda x:x[0]); model=dict(candidates)[chosen]
        y=arrays["test"][1]; probs=softmax(logits(model,ds["test"],flip)/temp,axis=-1); pred=probs.argmax(1)
        result={"model":"EfficientNetV2B0 with validation-selected TTA","classes":list(CLASSES),"input_size":CLF_SIZE,
                "temperature":temp,"tta_hflip":flip,"selected_phase":chosen,"validation_log_loss":val_loss,
                "patient_ids_available":all(r.get("patient_id") for rr in rows.values() for r in rr),
                "n_test":len(y),"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
                "log_loss":float(log_loss(y,probs,labels=list(range(4)))),
                "report":classification_report(y,pred,labels=list(range(4)),target_names=list(CLASSES),output_dict=True,zero_division=0),
                "confusion_matrix":confusion_matrix(y,pred,labels=list(range(4))).tolist(),"history":{"initial":h1,"fine_tune":h2}}
    else:
        # Select phase, test-time flip, and threshold exclusively on validation at native coordinates.
        truth=[mask_truth(r) for r in rows["val"]]; options=[]
        for label,m in candidates:
            normal=seg_prob(m,ds["val"],False); flipped=seg_prob(m,ds["val"],True)
            for flip,probs in [(False,normal),(True,flipped)]:
                for q in (.30,.40,.50,.60,.70):
                    v=float(np.mean([dice_iou(restore_mask(prob,g,q),y)[0] for prob,(g,y) in zip(probs,truth)]))
                    options.append((v,label,flip,q))
        val_dice,chosen,flip,q=max(options,key=lambda x:x[0]); model=dict(candidates)[chosen]
        probs=seg_prob(model,ds["test"],flip); groups={}; by_class={}; dice=[]; iou=[]
        for row,prob in zip(rows["test"],probs):
            g,y=mask_truth(row); d,j=dice_iou(restore_mask(prob,g,q),y)
            dice.append(d); iou.append(j); groups.setdefault(row["patient_id"],[]).append(d); by_class.setdefault(row["label"],[]).append(d)
        result={"model":"EfficientNetB0 pretrained attention U-Net","input_size":SEG_SIZE,"threshold":q,"tta_hflip":flip,
                "selected_phase":chosen,"validation_dice":val_dice,"n_test":len(dice),"patients_test":len(groups),
                "dice":float(np.mean(dice)),"iou":float(np.mean(iou)),"patient_macro_dice":float(np.mean([np.mean(v) for v in groups.values()])),
                "dice_by_class":{k:float(np.mean(v)) for k,v in by_class.items()},"history":{k:h1.get(k,[])+h2.get(k,[]) for k in set(h1)|set(h2)}}
    result.update({"counts":{k:len(v) for k,v in rows.items()},"manifest_sha256":conf["manifest_sha256"]})
    tmp=final.with_name(f"{name}_temporary.keras"); model.save(tmp); tmp.replace(final); atomic_json(metrics,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("history","report","confusion_matrix")},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--task",choices=["all","classification","segmentation"],default="all")
    p.add_argument("--classification-manifest",type=Path,default=Path("data/classification/manifest.csv"))
    p.add_argument("--segmentation-manifest",type=Path,default=Path("data/segmentation/manifest.csv"))
    p.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    p.add_argument("--clf-head-epochs",type=int,default=6); p.add_argument("--clf-fine-epochs",type=int,default=18)
    p.add_argument("--seg-head-epochs",type=int,default=8); p.add_argument("--seg-fine-epochs",type=int,default=24)
    p.add_argument("--clf-batch",type=int,default=24); p.add_argument("--seg-batch",type=int,default=8)
    p.add_argument("--mixed-precision",action="store_true"); p.add_argument("--no-pretrained",action="store_true")
    a=p.parse_args(); a.artifacts.mkdir(parents=True,exist_ok=True); keras.utils.set_random_seed(42)
    if a.mixed_precision: keras.mixed_precision.set_global_policy("mixed_float16")
    if a.task in ("all","classification"): run_task(a,False)
    keras.backend.clear_session()
    if a.task in ("all","segmentation"): run_task(a,True)
if __name__=="__main__":main()

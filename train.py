"""Train and evaluate on distinct manifests. Never uses the test split for model selection."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.utils.class_weight import compute_class_weight
from brain_mri import CLASSES, CLF_SIZE, SEG_SIZE
from brain_mri.data import read_manifest, MRISequence
from brain_mri.models import classifier, attention_unet, bce_dice, hard_dice, hard_iou, baseline_classifier, baseline_unet
from brain_mri.imaging import restore_mask, preprocess
from PIL import Image

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")

def cb(monitor, mode, patience=7):
    return [keras.callbacks.EarlyStopping(monitor=monitor,mode=mode,patience=patience,restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor=monitor,mode=mode,patience=3,factor=.4,min_lr=1e-7)]

def history(h):
    return {k:[float(v) for v in values] for k,values in h.history.items()}

def make_sequences(manifest,batch,seg):
    rows=read_manifest(manifest,seg)
    return rows,{k:MRISequence(v,batch,seg,training=(k=="train")) for k,v in rows.items()}

def compile_classifier(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr,clipnorm=1.),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])

def fit_classifier(args):
    rows,ds=make_sequences(args.classification_manifest,args.batch,False)
    if args.baseline: model,backbone=baseline_classifier(),None
    else: model,backbone=classifier(not args.no_pretrained)
    weights=compute_class_weight(class_weight="balanced",classes=np.arange(4),
                                 y=np.asarray([CLASSES.index(r["label"]) for r in rows["train"]]))
    cw=dict(enumerate(weights.tolist()))
    if args.no_pretrained and backbone is not None: backbone.trainable=True
    compile_classifier(model,3e-4)
    h1=model.fit(ds["train"],validation_data=ds["val"],epochs=args.epochs,
                 class_weight=cw,callbacks=cb("val_loss","min"))
    best= model.evaluate(ds["val"],verbose=0,return_dict=True)["loss"]
    best_weights=model.get_weights()
    phases={"initial":history(h1)}
    if args.fine_epochs and not args.no_pretrained and backbone is not None:
        backbone.trainable=True
        for l in backbone.layers[:-35]: l.trainable=False
        for l in backbone.layers:
            if isinstance(l,keras.layers.BatchNormalization): l.trainable=False
        compile_classifier(model,1e-5)
        h2=model.fit(ds["train"],validation_data=ds["val"],epochs=args.fine_epochs,
                     class_weight=cw,callbacks=cb("val_loss","min",5))
        phases["fine_tune"]=history(h2)
        if model.evaluate(ds["val"],verbose=0,return_dict=True)["loss"]>best:
            model.set_weights(best_weights)
    model.save(args.artifacts/"classification_model.keras")
    # Temperature calibration is fitted ONLY on validation logits.
    val_logits=model.predict(ds["val"],verbose=0)
    val_y=np.array([CLASSES.index(r["label"]) for r in rows["val"]])
    def nll(t):
        z=val_logits/t
        return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(z)),val_y]))
    temperature=float(minimize_scalar(nll,bounds=(.25,6),method="bounded").x)
    logits=model.predict(ds["test"],verbose=1); probabilities=softmax(logits/temperature,axis=1)
    y=np.asarray([CLASSES.index(r["label"]) for r in rows["test"]]); pred=probabilities.argmax(axis=1)
    metrics={
        "model":"Shallow CNN baseline" if args.baseline else "EfficientNetB0", "classes":list(CLASSES), "input_size":CLF_SIZE,
        "temperature":temperature,"manifest_sha256":hashlib.sha256(args.classification_manifest.read_bytes()).hexdigest(),"n_test":len(y),"counts":{k:len(v) for k,v in rows.items()},
        "patient_ids_available":all(bool(r.get("patient_id")) for rr in rows.values() for r in rr),
        "accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "log_loss":float(log_loss(y,probabilities,labels=list(range(4)))),
        "report":classification_report(y,pred,labels=list(range(4)),target_names=list(CLASSES),output_dict=True,zero_division=0),
        "confusion_matrix":confusion_matrix(y,pred,labels=list(range(4))).tolist(),"history":phases
    }
    dump(args.artifacts/"classification_metrics.json",metrics)
    print(json.dumps({k:metrics[k] for k in ("accuracy","balanced_accuracy","log_loss","n_test")},indent=2))

def scores(mask,y):
    m=np.asarray(mask,dtype=bool); t=np.asarray(y,dtype=bool)
    inter=int(np.logical_and(m,t).sum()); total=int(m.sum()+t.sum()); union=int(np.logical_or(m,t).sum())
    return (2*inter/total if total else 1.,inter/union if union else 1.)

def fit_segmenter(args):
    rows,ds=make_sequences(args.segmentation_manifest,max(1,args.batch//2),True)
    model=baseline_unet() if args.baseline else attention_unet()
    model.compile(optimizer=keras.optimizers.Adam(3e-4,clipnorm=1.),loss=bce_dice,metrics=[hard_dice,hard_iou])
    h=model.fit(ds["train"],validation_data=ds["val"],epochs=args.seg_epochs,callbacks=cb("val_hard_dice","max"))
    model.save(args.artifacts/"segmentation_model.keras")
    # Tune threshold on validation masks in ORIGINAL pixel coordinates, not test.
    candidates=np.arange(.30,.71,.05)
    val_scores={float(q):[] for q in candidates}
    for row in rows["val"]:
        with Image.open(row["image"]) as im: x,geo=preprocess(im,SEG_SIZE,True)
        with Image.open(row["mask"]) as m: y=np.asarray(m.convert("L"))>0
        p=model(x[None],training=False).numpy()[0]
        for q in val_scores: val_scores[q].append(scores(restore_mask(p,geo,q),y)[0])
    threshold=max(val_scores,key=lambda q:(np.mean(val_scores[q]),-abs(q-.5)))
    test_loss=float(model.evaluate(ds["test"],return_dict=True,verbose=0)["loss"])
    dice=[]; iou=[]; groups={}; by_class={}
    for row in rows["test"]:
        with Image.open(row["image"]) as im: x,geo=preprocess(im,SEG_SIZE,True)
        with Image.open(row["mask"]) as m: y=np.asarray(m.convert("L"))>0
        p=model(x[None],training=False).numpy()[0]
        d,j=scores(restore_mask(p,geo,threshold),y)
        dice.append(d); iou.append(j)
        groups.setdefault(row["patient_id"],[]).append(d)
        by_class.setdefault(row["label"],[]).append(d)
    metrics={"model":"Vanilla U-Net baseline" if args.baseline else "Attention residual U-Net","input_size":SEG_SIZE,"threshold":float(threshold),
             "manifest_sha256":hashlib.sha256(args.segmentation_manifest.read_bytes()).hexdigest(),"n_test":len(dice),"patients_test":len(groups),"counts":{k:len(v) for k,v in rows.items()},
             "dice":float(np.mean(dice)),"iou":float(np.mean(iou)),
             "patient_macro_dice":float(np.mean([np.mean(x) for x in groups.values()])),
             "dice_by_class":{k:float(np.mean(x)) for k,x in by_class.items()},
             "test_loss":test_loss,"history":history(h)}
    dump(args.artifacts/"segmentation_metrics.json",metrics)
    print(json.dumps({k:metrics[k] for k in ("dice","iou","patient_macro_dice","n_test")},indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["all","classification","segmentation"],default="all")
    p.add_argument("--classification-manifest",type=Path,default=Path("data/classification/manifest.csv"))
    p.add_argument("--segmentation-manifest",type=Path,default=Path("data/segmentation/manifest.csv"))
    p.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    p.add_argument("--epochs",type=int,default=18); p.add_argument("--fine-epochs",type=int,default=12)
    p.add_argument("--seg-epochs",type=int,default=40); p.add_argument("--batch",type=int,default=16)
    p.add_argument("--baseline",action="store_true",help="Train reference-style shallow CNN and vanilla U-Net for matched-split comparison.")
    p.add_argument("--no-pretrained",action="store_true"); p.add_argument("--mixed-precision",action="store_true")
    args=p.parse_args()
    if args.baseline and args.artifacts==Path("artifacts"): args.artifacts=Path("baseline_artifacts")
    if min(args.epochs,args.seg_epochs,args.batch)<1 or args.fine_epochs<0: p.error("Invalid epochs or batch size.")
    keras.utils.set_random_seed(42)
    if args.mixed_precision: keras.mixed_precision.set_global_policy("mixed_float16")
    args.artifacts.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if args.task in ("all","classification"): fit_classifier(args)
    keras.backend.clear_session()
    if args.task in ("all","segmentation"): fit_segmenter(args)
    print(f"Completed in {(time.monotonic()-start)/60:.1f} min. Artifacts in {args.artifacts}")
if __name__=="__main__": main()

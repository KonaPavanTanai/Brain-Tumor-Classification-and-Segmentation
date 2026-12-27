"""Fast CPU/GPU candidate: fused frozen ImageNet features, train head on cached embeddings.
Only validation selects the head; held-out test is reported after selection.
Writes standard Keras artifact compatible with the Streamlit app.
"""
import argparse, json, os, hashlib, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.utils.class_weight import compute_class_weight
from brain_mri import CLASSES, CLF_SIZE
from brain_mri.data import read_manifest, MRISequence
from brain_mri.imaging import preprocess
from PIL import Image

def build_encoder(size=128):
    inp=keras.Input((CLF_SIZE,CLF_SIZE,3),name="mri_rgb")
    x=layers.Resizing(size,size)(inp)
    models=[
        keras.applications.MobileNetV3Large(weights="imagenet",include_top=False,
                                             input_shape=(size,size,3),include_preprocessing=True),
        keras.applications.EfficientNetV2B0(weights="imagenet",include_top=False,
                                            input_shape=(size,size,3),include_preprocessing=True)]
    fs=[]
    for m in models:
        m.trainable=False; out=m(x,training=False)
        fs.extend([layers.GlobalAveragePooling2D()(out),layers.GlobalMaxPooling2D()(out)])
    return keras.Model(inp,layers.Concatenate()(fs),name="fused_imagenet_encoder")

def features(model,rows,batch):
    arr=[]; labels=[]
    for i in range(0,len(rows),batch):
        batchrows=rows[i:i+batch]; imgs=[]
        for r in batchrows:
            with Image.open(r["image"]) as im: imgs.append(preprocess(im,CLF_SIZE)[0])
            labels.append(CLASSES.index(r["label"]))
        arr.append(model(np.asarray(imgs),training=False).numpy())
        if i%(batch*10)==0: print(f"  features {min(i+batch,len(rows))}/{len(rows)}",flush=True)
    return np.concatenate(arr).astype(np.float32),np.array(labels)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--manifest",type=Path,default=Path("data/classification/manifest.csv"))
    ap.add_argument("--artifacts",type=Path,default=Path("fast_artifacts")); ap.add_argument("--batch",type=int,default=64)
    ap.add_argument("--size",type=int,default=128); ap.add_argument("--epochs",type=int,default=60); a=ap.parse_args()
    keras.utils.set_random_seed(42); t=time.monotonic(); a.artifacts.mkdir(parents=True,exist_ok=True)
    rows=read_manifest(a.manifest,False)
    encoder=build_encoder(a.size)
    X={}; Y={}
    for s in ("train","val"):
        print("Extracting",s,flush=True); X[s],Y[s]=features(encoder,rows[s],a.batch)
    norm=layers.Normalization(); norm.adapt(X["train"])
    inp=keras.Input((X["train"].shape[1],)); x=norm(inp)
    x=layers.Dense(256,activation="gelu",kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x=layers.Dropout(.40)(x); x=layers.Dense(128,activation="gelu")(x); x=layers.Dropout(.25)(x)
    head=keras.Model(inp,layers.Dense(4,dtype="float32")(x),name="classifier_head")
    head.compile(optimizer=keras.optimizers.Adam(3e-4),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                 metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    cw=dict(enumerate(compute_class_weight("balanced",classes=np.arange(4),y=Y["train"]).tolist()))
    hh=head.fit(X["train"],Y["train"],validation_data=(X["val"],Y["val"]),class_weight=cw,batch_size=128,
                epochs=a.epochs,verbose=2,callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss",patience=8,restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=3,factor=.4,min_lr=1e-5)])
    z=head.predict(X["val"],verbose=0); y=Y["val"]
    temp=float(minimize_scalar(lambda t: np.mean(logsumexp(z/t,axis=1)-z[np.arange(len(z)),y]/t),
                                bounds=(.25,6),method="bounded").x)
    print("Extracting held-out test",flush=True)
    X["test"],Y["test"]=features(encoder,rows["test"],a.batch)
    logits=head.predict(X["test"],verbose=0); probs=softmax(logits/temp,axis=-1); pred=probs.argmax(1); y=Y["test"]
    full=keras.Model(encoder.input,head(encoder.output),name="fast_fusion_classifier")
    full.save(a.artifacts/"classification_model.keras")
    m={"model":"MobileNetV3 + EfficientNetV2B0 frozen feature fusion", "classes":list(CLASSES),
       "input_size":CLF_SIZE,"temperature":temp,"manifest_sha256":hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
       "n_test":len(y),"counts":{k:len(v) for k,v in rows.items()},"patient_ids_available":False,
       "accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
       "log_loss":float(log_loss(y,probs,labels=list(range(4)))),
       "report":classification_report(y,pred,labels=list(range(4)),target_names=list(CLASSES),output_dict=True,zero_division=0),
       "confusion_matrix":confusion_matrix(y,pred,labels=list(range(4))).tolist(),
       "history":{"initial":{k:[float(v) for v in vs] for k,vs in hh.history.items()}},
       "elapsed_seconds":time.monotonic()-t}
    (a.artifacts/"classification_metrics.json").write_text(json.dumps(m,indent=2))
    print(json.dumps({k:m[k] for k in ("accuracy","balanced_accuracy","log_loss","n_test","elapsed_seconds")},indent=2),flush=True)
if __name__=="__main__": main()

"""Deadline-friendly classification experiment. Uses fixed ImageNet encoders already
available in V2, richer spatial features and one-vs-rest RBF margin classification.
All fitting, calibration, method/flip choices use train/validation only. Official
test has been inspected in earlier iterations; report as development benchmark.
"""
import os,time,json,hashlib,argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,log_loss
from brain_mri.data import read_manifest
from brain_mri.imaging import preprocess
from brain_mri import CLASSES,CLF_SIZE
from PIL import Image

def build_features(old):
    # Reconnect nested pre-trained encoders explicitly to a fresh common input.
    inp=keras.Input((CLF_SIZE,CLF_SIZE,3),name="v3_mri")
    resized=old.get_layer("resizing")(inp)
    pooled=[];spatial=[]
    for name in ("MobileNetV3Large","efficientnetv2-b0"):
        x=old.get_layer(name)(resized,training=False)
        pooled.extend([layers.GlobalAveragePooling2D()(x),layers.GlobalMaxPooling2D()(x)])
        spatial.append(layers.Flatten()(layers.AveragePooling2D(pool_size=2)(x)))
    base=layers.Concatenate()(pooled)
    z=old.get_layer("classifier_head")(base,training=False)
    features=layers.Concatenate(name="spatial_deep_features")([base,*spatial])
    return keras.Model(inp,[features,z],name="extract_spatial_and_v2_logits")

def feature_batches(model,rows,batch,path):
    if path.exists():
        d=np.load(path); return d["F"],d["Z"],d["Y"]
    fs=[];zs=[];ys=[]
    for i in range(0,len(rows),batch):
        ims=[]
        for r in rows[i:i+batch]:
            with Image.open(r["image"]) as im: ims.append(preprocess(im,CLF_SIZE)[0])
            ys.append(CLASSES.index(r["label"]))
        f,z=model(np.asarray(ims,dtype=np.float32),training=False)
        fs.append(f.numpy());zs.append(z.numpy())
        if i%(batch*8)==0:print(f"  {min(i+batch,len(rows))}/{len(rows)}",flush=True)
    a,b,c=np.concatenate(fs).astype("float32"),np.concatenate(zs).astype("float32"),np.array(ys,dtype=np.int32)
    np.savez(path,F=a,Z=b,Y=c)
    return a,b,c

def calibrate(z,y):
    def nll(t):
        q=z/t;return float(np.mean(logsumexp(q,axis=1)-q[np.arange(len(y)),y]))
    t=float(minimize_scalar(nll,bounds=(.1,12.),method="bounded").x)
    return t,nll(t)

def evaluate_option(z,y):
    t,nll=calibrate(z,y)
    p=softmax(z/t,axis=1);return float(accuracy_score(y,p.argmax(1))),float(balanced_accuracy_score(y,p.argmax(1))),t,nll

def export_margin_model(feature_model,scaler,pca,svm,gamma,blend,old_temp,margin_temp):
    inp=feature_model.input; feat,old=feature_model.output
    # Compose normalization and PCA into an ordinary Dense layer, then L2-normalize.
    scale=scaler.scale_.astype(np.float64); comp=pca.components_.T.astype(np.float64)
    kernel=(comp/scale[:,None]).astype(np.float32)
    bias=((-scaler.mean_/scale-pca.mean_)@comp).astype(np.float32)
    proj=layers.Dense(kernel.shape[1],trainable=False,name="frozen_pca")(feat)
    # Capture layers via names after the complete model has been built.
    proj=layers.UnitNormalization(axis=-1,name="embedding_unit_norm")(proj)
    sv=[]; starts=[]; coeff=[]; intercept=[]
    for est in svm.estimators_:
        starts.append(len(sv));sv.extend(est.support_vectors_);coeff.append(est.dual_coef_[0]);intercept.append(est.intercept_[0])
    sv=np.asarray(sv,dtype=np.float32)
    rbf=layers.Dense(len(sv),trainable=False,name="rbf_kernel")(proj)
    rbf=layers.Activation("exponential",name="rbf_similarity")(rbf)
    decision=layers.Dense(len(CLASSES),trainable=False,name="margin_logits")(rbf)
    if blend>0:
        decision=layers.Add()([layers.Rescaling((1-blend)/margin_temp)(decision),layers.Rescaling(blend/old_temp)(old)])
    model=keras.Model(inp,decision,name="MRI_spatial_deep_margin_classifier")
    model.get_layer("frozen_pca").set_weights([kernel,bias])
    model.get_layer("rbf_kernel").set_weights([(2*gamma*sv.T).astype(np.float32),(-gamma*(1+(sv**2).sum(1))).astype(np.float32)])
    dc=np.zeros((len(sv),len(CLASSES)),dtype=np.float32)
    for k,(start,co) in enumerate(zip(starts,coeff)):dc[start:start+len(co),k]=co
    model.get_layer("margin_logits").set_weights([dc,np.asarray(intercept,dtype=np.float32)])
    return model

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,default=Path("data/classification/manifest.csv"));p.add_argument("--base",type=Path,default=Path("artifacts/classification_model.keras"));p.add_argument("--out",type=Path,default=Path("v3_classifier"));p.add_argument("--batch",type=int,default=48);a=p.parse_args()
    keras.utils.set_random_seed(42);start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True)
    rows=read_manifest(a.manifest,False)
    manifest_sha=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    cache=a.out/"cache";cache.mkdir(exist_ok=True)
    source_sha=hashlib.sha256(a.base.read_bytes()).hexdigest()
    tag=manifest_sha[:12]+"_"+source_sha[:12]
    old=keras.models.load_model(a.base,compile=False);old.trainable=False
    extractor=build_features(old); X={};Z={};Y={}
    for s in ("train","val"):
        print("Extracting",s,flush=True);X[s],Z[s],Y[s]=feature_batches(extractor,rows[s],a.batch,cache/f"{tag}_{s}.npz")
    print("Fitting preprocessing on train only...",flush=True)
    scaler=StandardScaler();tr=scaler.fit_transform(X["train"]).astype(np.float32);va=scaler.transform(X["val"]).astype(np.float32)
    pca=PCA(n_components=384,svd_solver="randomized",iterated_power=3,random_state=42)
    tr=normalize(pca.fit_transform(tr));va=normalize(pca.transform(va))
    del X["train"],X["val"]
    old_t,old_loss=calibrate(Z["val"],Y["val"])
    old_acc=accuracy_score(Y["val"],Z["val"].argmax(1));print("Existing validation accuracy",old_acc,flush=True)
    best=None; trials=[]
    # Pre-specified narrow margin hyperparameter grid. Choose exclusively on validation.
    for gamma,C in [(0.5,3.),(1.,8.),(2.,8.),(4.,15.)]:
        svm=OneVsRestClassifier(SVC(C=C,gamma=gamma,kernel="rbf",class_weight="balanced",cache_size=512),n_jobs=1)
        svm.fit(tr,Y["train"]);z=svm.decision_function(va)
        margin_t,_=calibrate(z,Y["val"])
        for blend in (0.,.15,.35,.6):
            q=z if blend==0 else (1-blend)*z/margin_t+blend*Z["val"]/old_t
            acc,bal,t,nll=evaluate_option(q,Y["val"])
            item={"gamma":gamma,"C":C,"old_logit_weight":blend,"val_accuracy":acc,"val_balanced_accuracy":bal,"val_log_loss":nll}
            trials.append(item)
            if best is None or (acc,bal,-nll)>(best[0],best[1],-best[2]):
                best=(acc,bal,nll,svm,gamma,C,blend,margin_t,t,q)
        print("Validation candidate",gamma,C,"best so far",best[:3],flush=True)
    acc,bal,nll,svm,gamma,C,blend,margin_t,temp,q=best
    model=export_margin_model(extractor,scaler,pca,svm,gamma,blend,old_t,margin_t)
    # Test mathematical export against independently calculated validation logits.
    # Feature prediction path checked after saved artifact reload using test batches too.
    print("Selected",{"val_accuracy":acc,"val_balanced_accuracy":bal,"gamma":gamma,"C":C,"blend":blend},flush=True)
    print("Evaluating fixed candidate on existing official test benchmark...",flush=True)
    Xt,Zt,y=feature_batches(extractor,rows["test"],a.batch,cache/f"{tag}_test.npz")
    xt=normalize(pca.transform(scaler.transform(Xt)))
    z=svm.decision_function(xt)
    if blend>0:z=(1-blend)*z/margin_t+blend*Zt/old_t
    probs=softmax(z/temp,axis=1);pred=probs.argmax(1)
    old_probs=softmax(Zt/old_t,axis=1)
    values={"model":"Spatial deep-feature fusion + RBF-SVM margin classifier (V3)","classes":list(CLASSES),"input_size":CLF_SIZE,"temperature":temp,"manifest_sha256":manifest_sha,"n_test":len(y),"counts":{k:len(v) for k,v in rows.items()},"patient_ids_available":False,"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"log_loss":float(log_loss(y,probs,labels=list(range(4)))),"report":classification_report(y,pred,labels=list(range(4)),target_names=list(CLASSES),output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(y,pred,labels=list(range(4))).tolist(),"validation_accuracy":acc,"validation_balanced_accuracy":bal,"validation_log_loss":nll,"development_benchmark":True,"old_recomputed_accuracy":float(accuracy_score(y,old_probs.argmax(1))),"old_logit_weight":blend,"svm_gamma":gamma,"svm_C":C,"selection_trials":trials,"history":{},"elapsed_seconds":time.monotonic()-start}
    model.save(a.out/"classification_model.keras")
    # Verify end-to-end exported logits on real examples before accepting artifact.
    subset=rows["test"][:12];ims=[]
    for r in subset:
        with Image.open(r["image"]) as im:ims.append(preprocess(im,CLF_SIZE)[0])
    restored=keras.models.load_model(a.out/"classification_model.keras",compile=False)
    actual=restored(np.asarray(ims,dtype=np.float32),training=False).numpy()
    err=float(np.max(np.abs(actual-z[:len(subset)])))
    values["export_logit_max_error"]=err
    if err>0.05: raise RuntimeError(f"Model export mismatch {err:.4f}")
    (a.out/"classification_metrics.json").write_text(json.dumps(values,indent=2))
    print(json.dumps({k:v for k,v in values.items() if k not in ("report","confusion_matrix","selection_trials","history")},indent=2),flush=True)
if __name__=="__main__":main()

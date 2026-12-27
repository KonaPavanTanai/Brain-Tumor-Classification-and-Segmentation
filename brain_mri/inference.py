"""Batched, reportable inference. Never substitutes random weights."""
from pathlib import Path
import json
import time
import numpy as np
from scipy.special import softmax
from . import CLASSES, CLF_SIZE, SEG_SIZE
from .imaging import preprocess, restore_mask, overlay, normalize
from .refine import tta_transforms, apply_transform, refine_mask

def load_metrics(directory,name):
    p=Path(directory)/f"{name}_metrics.json"
    if not p.exists(): return {}
    return json.loads(p.read_text(encoding="utf-8"))

def load_models(directory,allow_classification_only=False):
    from tensorflow import keras
    root=Path(directory)
    required=[root/"classification_model.keras",root/"segmentation_model.keras"]
    if not required[0].is_file():
        raise FileNotFoundError("Train the classification model before running inference.")
    if not required[1].is_file() and not allow_classification_only:
        raise FileNotFoundError("Train both models before running hybrid inference.")
    cm=load_metrics(root,"classification"); sm=load_metrics(root,"segmentation")
    if cm.get("classes")!=list(CLASSES) or cm.get("input_size")!=CLF_SIZE or (required[1].is_file() and sm.get("input_size")!=SEG_SIZE):
        raise ValueError("Missing/incompatible training metadata. Use artifacts from the supplied train.py.")
    return (keras.models.load_model(required[0],compile=False),keras.models.load_model(required[1],compile=False) if required[1].is_file() else None,cm,sm)

def analyze(slices,models,segment_all=False,normal_gate=.8,batch_size=12,progress=None):
    clf,seg,cm,sm=models
    start=time.monotonic()
    all_probs=[]
    for start_idx in range(0,len(slices),batch_size):
        batch=slices[start_idx:start_idx+batch_size]
        x=np.stack([preprocess(s.image,CLF_SIZE)[0] for s in batch])
        z=clf.predict(x,verbose=0)
        if cm.get("tta_hflip",False): z=(z+clf.predict(x[:,:,::-1,:].copy(),verbose=0))/2
        all_probs.extend(softmax(z/float(cm["temperature"]),axis=-1))
        if progress: progress(.4*min(start_idx+len(batch),len(slices))/len(slices))
    probs=np.asarray(all_probs)
    normal_idx=CLASSES.index("notumor")
    # Gate only confidently normal slices; uncertain slices still undergo segmentation.
    chosen=[i for i,p in enumerate(probs) if seg is not None and (segment_all or p[normal_idx]<normal_gate)]
    masks=[None]*len(slices); overlays=[None]*len(slices)
    for offset in range(0,len(chosen),batch_size):
        inds=chosen[offset:offset+batch_size]
        prepared=[preprocess(slices[i].image,SEG_SIZE,True) for i in inds]
        seg_batch=np.stack([x for x,_ in prepared])
        mode=sm.get("tta_mode","hflip" if sm.get("tta_hflip",False) else "identity")
        transforms=tta_transforms(mode)
        prediction=sum(apply_transform(seg.predict(apply_transform(seg_batch,t),verbose=0),t) for t in transforms)/len(transforms)
        for i,(_,geo),p in zip(inds,prepared,prediction):
            masks[i]=refine_mask(restore_mask(p,geo,float(sm["threshold"])),sm.get("postprocess","none"))
        if progress: progress(.4+.6*min(offset+len(inds),len(chosen))/max(1,len(chosen)))
    results=[]
    for i,(s,p) in enumerate(zip(slices,probs)):
        original=normalize(s.image)
        mask=masks[i]
        results.append({"name":s.name,"probabilities":p,"prediction":CLASSES[int(p.argmax())],
                        "confidence":float(p.max()),"original":original,
                        "mask":mask,"mask_status":"generated" if mask is not None else ("segmenter_unavailable" if seg is None else "classifier_gate"),"overlay":overlay(s.image,mask) if mask is not None else original.convert("RGB"),
                        "area":int(mask.sum()) if mask is not None else None})
    if progress: progress(1.)
    return results,probs.mean(axis=0),time.monotonic()-start

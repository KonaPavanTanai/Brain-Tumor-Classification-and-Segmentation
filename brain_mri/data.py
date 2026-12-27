"""Manifest validation and deterministic Keras batch generator."""
import csv
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from scipy import ndimage
from tensorflow import keras
from . import CLASSES, CLF_SIZE, SEG_SIZE
from .imaging import preprocess, letterbox

def read_manifest(path, segmentation):
    path=Path(path)
    with path.open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("Empty manifest.")
    groups={}; hashes={}
    for r in rows:
        if r["split"] not in ("train","val","test"): raise ValueError("Invalid split.")
        if r["label"] not in CLASSES: raise ValueError(f"Unknown class {r['label']}")
        if r.get("patient_id"):
            if r["patient_id"] in groups and groups[r["patient_id"]]!=r["split"]:
                raise ValueError("Patient leakage across splits.")
            groups[r["patient_id"]]=r["split"]
        elif segmentation: raise ValueError("Segmentation requires patient_id for group-safe evaluation.")
        if r.get("pixel_hash"):
            if r["pixel_hash"] in hashes and hashes[r["pixel_hash"]]!=r["split"]:
                raise ValueError("Identical image in multiple splits.")
            hashes[r["pixel_hash"]]=r["split"]
        for field in ("image","mask") if segmentation else ("image",):
            p=path.parent/r[field]
            if not p.is_file(): raise FileNotFoundError(p)
            r[field]=str(p.resolve())
    result={s:[r for r in rows if r["split"]==s] for s in ("train","val","test")}
    for split,rr in result.items():
        if not rr: raise ValueError(f"Empty {split} split.")
        if not segmentation and set(r["label"] for r in rr)!=set(CLASSES):
            raise ValueError(f"All four classes are required in {split}.")
    return result

class MRISequence(keras.utils.Sequence):
    def __init__(self,rows,batch_size,segmentation,training=False,seed=42,**kwargs):
        super().__init__(**kwargs)
        self.rows=rows; self.batch_size=batch_size; self.segmentation=segmentation
        self.training=training; self.rng=np.random.default_rng(seed)
        self.indices=np.arange(len(rows)); self.on_epoch_end()

    def __len__(self): return int(np.ceil(len(self.rows)/self.batch_size))

    def on_epoch_end(self):
        if self.training: self.rng.shuffle(self.indices)

    def __getitem__(self,i):
        X=[]; Y=[]
        for j in self.indices[i*self.batch_size:(i+1)*self.batch_size]:
            row=self.rows[j]
            with Image.open(row["image"]) as im:
                x,geo=preprocess(im, SEG_SIZE if self.segmentation else CLF_SIZE,self.segmentation)
            if self.segmentation:
                with Image.open(row["mask"]) as mask:
                    if mask.size!=(geo[-2],geo[-1]): raise ValueError(f"Image/mask mismatch: {row['mask']}")
                    m,_=letterbox(mask.convert("L"),SEG_SIZE,mask=True)
                y=(m>0).astype(np.float32)[...,None]
                if self.training:
                    angle=self.rng.uniform(-8,8)
                    x=ndimage.rotate(x,angle,axes=(0,1),reshape=False,order=1,mode="constant")
                    y=ndimage.rotate(y,angle,axes=(0,1),reshape=False,order=0,mode="constant")
                    sx,sy=self.rng.integers(-8,9,size=2)
                    x=ndimage.shift(x,(sx,sy,0),order=1,mode="constant")
                    y=ndimage.shift(y,(sx,sy,0),order=0,mode="constant")
                    x=np.clip(x*self.rng.uniform(.9,1.1),0,1)
            else:
                y=CLASSES.index(row["label"])
            X.append(x); Y.append(y)
        return np.asarray(X,dtype=np.float32),np.asarray(Y,dtype=np.float32 if self.segmentation else np.int32)

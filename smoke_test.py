"""Check the two saved models with one supplied PNG/JPG. No training."""
import argparse
from pathlib import Path
from brain_mri.inference import load_models,analyze
from brain_mri.imaging import read_upload
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("image",type=Path)
a=p.parse_args()
slices,_=read_upload(a.image.read_bytes(),a.image.name)
models=load_models(Path(__file__).resolve().parent/"artifacts")
rs,probs,elapsed=analyze(slices,models,segment_all=True)
assert len(rs)==len(slices) and np.isfinite(probs).all() and abs(float(probs.sum())-1)<1e-5
for r,s in zip(rs,slices):
    assert r["mask"].shape==(s.image.height,s.image.width)
    assert r["overlay"].size==s.image.size
    print(r["name"],"prediction",r["prediction"],"score",round(r["confidence"],4),"mask_size",r["mask"].shape,"mask_pixels",r["area"])
print("Both models loaded and generated output:",round(elapsed,2),"seconds.")

"""Optional evaluation on a NEW paired, independently curated patient-disjoint dataset.

CSV columns image,mask,label,patient_id (relative paths to CSV folder).
All rows must be held out from both training sources; the user certifies that provenance.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from brain_mri import CLASSES
from brain_mri.imaging import Slice
from brain_mri.inference import load_models, analyze

def main():
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    p.add_argument("--segment-all",action="store_true")
    p.add_argument("--normal-gate",type=float,default=.8)
    p.add_argument("--confirm-independent",action="store_true",
                   help="Confirm these patients/scans were absent from both models' training and validation.")
    a=p.parse_args()
    if not a.confirm_independent: p.error("Use a genuinely independent evaluation dataset, then confirm its provenance.")
    if not 0<=a.normal_gate<=1: p.error("Gate must be between zero and one.")
    with a.manifest.open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    if not rows or set(r["label"] for r in rows)!=set(CLASSES):
        raise ValueError("Independent evaluation must cover all four classes.")
    if any(not r["patient_id"].strip() or r.get("split","test")!="test" for r in rows):
        raise ValueError("Require patient IDs and test-only rows.")
    models=load_models(a.artifacts)
    y=[]; pred=[]; dice=[]; ious=[]; groups={}; normal_fp=[]
    for offset in range(0,len(rows),12):
        subset=rows[offset:offset+12]; slices=[]
        for r in subset:
            with Image.open(a.manifest.parent/r["image"]) as im:
                slices.append(Slice(r["image"],im.copy()))
        results,_,_=analyze(slices,models,a.segment_all,a.normal_gate)
        for row,res in zip(subset,results):
            with Image.open(a.manifest.parent/row["mask"]) as im: truth=np.asarray(im.convert("L"))>0
            mask=res["mask"] if res["mask"] is not None else np.zeros_like(truth)
            if mask.shape!=truth.shape: raise ValueError(f"Mask/image mismatch: {row['image']}")
            if row["label"]=="notumor" and truth.any(): raise ValueError("No-tumor reference masks must be empty.")
            y.append(row["label"]); pred.append(res["prediction"])
            if truth.any():
                inter=np.logical_and(mask,truth).sum(); union=np.logical_or(mask,truth).sum()
                d=float(2*inter/(mask.sum()+truth.sum())); j=float(inter/union)
                dice.append(d); ious.append(j); groups.setdefault(row["patient_id"],[]).append(d)
            else: normal_fp.append(bool(mask.any()))
    if not dice or not normal_fp: raise ValueError("Require both positive and negative reference masks.")
    report={"n_test_slices":len(rows),"n_test_patients":len(set(r["patient_id"] for r in rows)),
            "normal_gate":a.normal_gate,"segment_all":a.segment_all,
            "accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=list(CLASSES),average="macro",zero_division=0)),
            "positive_dice":float(np.mean(dice)),"positive_iou":float(np.mean(ious)),
            "positive_patient_macro_dice":float(np.mean([np.mean(v) for v in groups.values()])),
            "empty_mask_false_positive_rate":float(np.mean(normal_fp)),
            "independence":"User-confirmed provenance; automatic patient overlap verification not possible for Kaggle."}
    out=a.artifacts/"hybrid_external_metrics.json"
    out.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=="__main__": main()

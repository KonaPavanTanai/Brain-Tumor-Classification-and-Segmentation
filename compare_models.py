"""Compare metrics on the same manifest splits. No fabricated results."""
from pathlib import Path
from brain_mri.inference import load_metrics
import argparse

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--improved",default="artifacts")
    p.add_argument("--baseline",default="baseline_artifacts")
    args=p.parse_args()
    print(f"{'Metric':<32} {'Baseline':>10} {'Improved':>10} {'Change':>12}")
    print("-"*68)
    for task,keys in [("classification",["accuracy","balanced_accuracy","log_loss"]),("segmentation",["dice","iou","patient_macro_dice"])]:
        a,b=load_metrics(args.baseline,task),load_metrics(args.improved,task)
        if not a or not b:
            print(f"{task}: train both models first.")
            continue
        if not a.get("manifest_sha256") or a.get("manifest_sha256")!=b.get("manifest_sha256"):
            raise ValueError("Manifest hashes differ; compare only identical manifests.")
        for key in keys:
            av,bv=a[key],b[key]
            print(f"{task+' '+key:<32} {av:10.4f} {bv:10.4f} {bv-av:+12.4f}")
    print("Compare only runs trained/evaluated on identical manifests. Positive loss change is worse.")
if __name__=="__main__": main()

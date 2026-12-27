"""Download/prepare public classification and segmentation data. Run from project root."""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
from sklearn.model_selection import train_test_split
from brain_mri import CLASSES
from brain_mri.imaging import pixel_hash, EXTENSIONS, normalize

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)

def prepare_classification(output, local=None):
    if local is None:
        import kagglehub
        local=Path(kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset"))
    else: local=Path(local)
    roots=[p for p in [local,*local.rglob("*")] if p.is_dir()]
    root=next((p for p in roots if (p/"Training").is_dir() and (p/"Testing").is_dir()),None)
    if root is None: raise ValueError(f"Expected Training and Testing directories below {local}")
    out=output/"classification"; (out/"images").mkdir(parents=True,exist_ok=True)
    unique={}; ambiguous=set(); skipped=0
    # Process test first, so duplicate images stay in the official test split.
    for folder, split in [("Testing","test"),("Training","train")]:
        for label in CLASSES:
            directory=root/folder/label
            if not directory.is_dir(): raise ValueError(f"Missing class: {directory}")
            for p in sorted(directory.rglob("*")):
                if p.suffix.lower() not in EXTENSIONS or not p.is_file(): continue
                try:
                    with Image.open(p) as im:
                        digest=pixel_hash(im)
                except (OSError,ValueError):
                    skipped+=1; continue
                if digest in unique:
                    if unique[digest][1]!=label: ambiguous.add(digest)
                    skipped+=1
                else: unique[digest]=(p,label,split)
    records=[(key,*r) for key,r in unique.items() if key not in ambiguous]
    training=[r for r in records if r[3]=="train"]
    testing=[r for r in records if r[3]=="test"]
    train,val=train_test_split(training,test_size=.17,random_state=42,stratify=[r[2] for r in training])
    rows=[]
    for split,items in [("train",train),("val",val),("test",testing)]:
        for key,src,label,_ in items:
            dest=out/"images"/f"{key}{src.suffix.lower()}"
            shutil.copyfile(src,dest)
            rows.append({"image":dest.relative_to(out).as_posix(),"label":label,"split":split,"patient_id":"",
                         "pixel_hash":key})
    write_csv(out/"manifest.csv", rows,["image","label","split","patient_id","pixel_hash"])
    print(f"Classification split counts: {len(train)} train, {len(val)} val, {len(testing)} test. "
          f"Skipped {skipped} duplicate/unreadable files; removed {len(ambiguous)} conflicting hashes.")
    print("WARNING: dataset has no patient IDs; exact deduplication is not patient-disjoint or near-duplicate proof.")

def prepare_segmentation(output, hf_id):
    from datasets import load_dataset
    dataset=load_dataset(hf_id, revision="42d58a61c6813e4800a71eca105449b4acf6f549" if hf_id=="Srushrey/Figshare_Brain_Tumor" else None)
    out=output/"segmentation"; (out/"images").mkdir(parents=True,exist_ok=True); (out/"masks").mkdir(exist_ok=True)
    rows=[]; patients={}; ids=set()
    for subset in dataset.values():
        for row in subset:
            pid=str(row["pid"]).strip()
            if not pid or pid.lower() in {"none","nan"}: raise ValueError("Missing patient ID.")
            fold=int(row["fold"])
            if fold not in range(1,6): raise ValueError("Invalid fold.")
            split="test" if fold==1 else "val" if fold==2 else "train"
            if pid in patients and patients[pid]!=split: raise ValueError(f"Patient overlap: {pid}")
            patients[pid]=split
            ident=hashlib.sha256(str(row["id"]).encode()).hexdigest()[:16]
            if ident in ids: raise ValueError("Duplicate segmentation slice ID.")
            ids.add(ident)
            image=row["image"]; mask=row["mask"]
            if image.size!=mask.size: raise ValueError("Mismatched image/mask shape.")
            ip=out/"images"/f"{ident}.png"; mp=out/"masks"/f"{ident}.png"
            # Preserve the original grayscale precision, including 16-bit MRI.
            try: image.save(ip)
            except OSError: normalize(image).save(ip)
            Image.fromarray((np.asarray(mask.convert("L"))>0).astype(np.uint8)*255).save(mp)
            label=str(row["label_name"]).lower()
            if label not in CLASSES[:3]: raise ValueError(f"Unrecognized segmentation label {label}")
            rows.append({"image":ip.relative_to(out).as_posix(),"mask":mp.relative_to(out).as_posix(),
                         "label":label,"patient_id":pid,"split":split})
    write_csv(out/"manifest.csv",rows,["image","mask","label","patient_id","split"])
    for split in ("train","val","test"):
        rr=[r for r in rows if r["split"]==split]
        print(f"{split}: {len(rr)} MRI/mask pairs from {len(set(r['patient_id'] for r in rr))} patients")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["all","classification","segmentation"],default="all")
    p.add_argument("--output",type=Path,default=Path("data"))
    p.add_argument("--classification-dir",type=Path,help="Use existing Kaggle download instead of downloading.")
    p.add_argument("--figshare-hf-id",default="Srushrey/Figshare_Brain_Tumor")
    args=p.parse_args()
    if args.task in ("all","classification"): prepare_classification(args.output,args.classification_dir)
    if args.task in ("all","segmentation"): prepare_segmentation(args.output,args.figshare_hf_id)
if __name__=="__main__": main()

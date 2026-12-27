"""Prepare original pinned Figshare mirror Parquet shards locally (same V2 split/paths)."""
from pathlib import Path
import io,hashlib,csv,argparse
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from brain_mri import CLASSES
from brain_mri.imaging import normalize
from prepare_data import write_csv

def main():
 p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,default=Path("data/segmentation"));a=p.parse_args()
 out=a.output;(out/"images").mkdir(parents=True,exist_ok=True);(out/"masks").mkdir(exist_ok=True)
 rows=[];groups={};ids=set()
 for f in [a.input/f"train_{i}.parquet" for i in range(3)]+[a.input/"test.parquet"]:
  print("Reading",f,flush=True)
  for batch in pq.ParquetFile(f).iter_batches(batch_size=16,columns=["id","pid","fold","label_name","image","mask"]):
   for row in batch.to_pylist():
    pid=str(row["pid"]).strip();fold=int(row["fold"]);split="test" if fold==1 else "val" if fold==2 else "train"
    if groups.get(pid,split)!=split: raise ValueError("Patient overlap")
    groups[pid]=split
    ident=hashlib.sha256(str(row["id"]).encode()).hexdigest()[:16]
    if ident in ids:raise ValueError("Duplicate slice")
    ids.add(ident)
    image=Image.open(io.BytesIO(row["image"]["bytes"]));mask=Image.open(io.BytesIO(row["mask"]["bytes"]))
    if image.size!=mask.size:raise ValueError("Shape mismatch")
    ip=out/"images"/f"{ident}.png";mp=out/"masks"/f"{ident}.png"
    if image.format=="PNG":ip.write_bytes(row["image"]["bytes"])
    else:image.save(ip)
    if mask.format=="PNG":mp.write_bytes(row["mask"]["bytes"])
    else:Image.fromarray((np.asarray(mask.convert("L"))>0).astype(np.uint8)*255).save(mp)
    rows.append({"image":ip.relative_to(out).as_posix(),"mask":mp.relative_to(out).as_posix(),"label":str(row["label_name"]).lower(),"patient_id":pid,"split":split})
 write_csv(out/"manifest.csv",rows,["image","mask","label","patient_id","split"])
 print("Manifest SHA256",hashlib.sha256((out/"manifest.csv").read_bytes()).hexdigest(),flush=True)
 for s in ("train","val","test"):
  rr=[r for r in rows if r["split"]==s];print(s,len(rr),len(set(r["patient_id"] for r in rr)),flush=True)
if __name__=="__main__":main()

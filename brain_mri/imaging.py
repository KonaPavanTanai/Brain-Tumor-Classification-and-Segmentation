"""Shared training/inference preprocessing and archive I/O."""
import hashlib
import io
import re
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_FILES = 500
MAX_BYTES = 200 * 1024**2
MAX_PIXELS = 2_000_000
MAX_TOTAL_PIXELS = 80_000_000
RESAMPLE = Image.Resampling

@dataclass
class Slice:
    name: str
    image: Image.Image

def natural_key(s):
    return tuple((1, int(x)) if x.isdigit() else (0, x.lower()) for x in re.split(r"(\d+)", s))

def grayscale(image):
    image = ImageOps.exif_transpose(image)
    if image.mode in ("I", "F", "I;16", "I;16B", "I;16L", "L"):
        a = np.asarray(image, dtype=np.float32)
    else:
        a = np.asarray(image.convert("L"), dtype=np.float32)
    return a

def normalize(image):
    a = grayscale(image) if isinstance(image, Image.Image) else np.asarray(image, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite two-dimensional grayscale image.")
    # Keep background zero; robust percentile clip nonzero tissue intensity.
    a = np.maximum(a, 0)
    tissue = a[a > 0]
    if not len(tissue):
        return Image.fromarray(np.zeros_like(a, dtype=np.uint8))
    hi = float(np.percentile(tissue, 99.5))
    if hi <= 0: hi = 1
    b = np.clip(a / hi, 0, 1)
    return Image.fromarray(np.rint(255*b).astype(np.uint8))

def letterbox(image, size, mask=False):
    w,h = image.size
    scale = min(size/w, size/h)
    rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
    left, top = (size-rw)//2,(size-rh)//2
    resized = image.resize((rw,rh), RESAMPLE.NEAREST if mask else RESAMPLE.BILINEAR)
    canvas = Image.new("L", (size,size))
    canvas.paste(resized,(left,top))
    return np.asarray(canvas), (left,top,rw,rh,w,h)

def preprocess(image, size, segmentation=False):
    arr, geometry = letterbox(normalize(image),size)
    arr=arr.astype(np.float32)
    if segmentation:
        return arr[...,None]/255.,geometry
    return np.repeat(arr[...,None],3,axis=-1),geometry

def restore_mask(prob, geometry, threshold=0.5):
    left,top,rw,rh,w,h=geometry
    p=np.asarray(prob,dtype=np.float32).squeeze()
    cropped=p[top:top+rh,left:left+rw]
    resized=np.asarray(Image.fromarray(cropped).resize((w,h),RESAMPLE.BILINEAR))
    return resized >= threshold

def overlay(image, mask, alpha=0.52):
    base=np.asarray(normalize(image).convert("RGB"),dtype=np.float32).copy()
    mask=np.asarray(mask,dtype=bool)
    if mask.shape != base.shape[:2]: raise ValueError("Mask and image shapes do not match.")
    base[mask]=base[mask]*(1-alpha)+np.array([255,61,72])*alpha
    return Image.fromarray(np.clip(base,0,255).astype(np.uint8))

def checked_image(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height > MAX_PIXELS or min(im.size)<16:
                raise ValueError("Image dimensions outside supported range.")
            if getattr(im,"n_frames",1)!=1:
                raise ValueError("Upload single-frame MRI slices.")
            return ImageOps.exif_transpose(im).copy()

def read_upload(data, filename):
    if len(data)>MAX_BYTES: raise ValueError("Upload exceeds 200 MB.")
    slices=[]; skipped=[]; total_pixels=0
    name=PurePosixPath(filename)
    if name.suffix.lower()!=".zip":
        if name.suffix.lower() not in EXTENSIONS: raise ValueError("Unsupported input extension.")
        return [Slice(name.name,checked_image(data))], skipped
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        candidates=[]
        for info in archive.infolist():
            path=PurePosixPath(info.filename.replace("\\","/"))
            if info.is_dir() or any(x.startswith(".") or x=="__MACOSX" for x in path.parts):
                continue
            if path.suffix.lower() in EXTENSIONS:
                candidates.append(info)
        if not candidates: raise ValueError("No supported image files in ZIP.")
        if len(candidates)>MAX_FILES: raise ValueError(f"Maximum {MAX_FILES} slices per analysis.")
        if sum(i.file_size for i in candidates)>MAX_BYTES: raise ValueError("Expanded images exceed 200 MB.")
        for info in sorted(candidates,key=lambda x:natural_key(x.filename)):
            # Read in memory only: no extractall, no traversal or writing user input to disk.
            try:
                im=checked_image(archive.read(info))
                total_pixels+=im.width*im.height
                slices.append(Slice(info.filename,im))
            except (OSError,ValueError,RuntimeError,Image.DecompressionBombWarning,Image.DecompressionBombError):
                skipped.append(info.filename)
            if total_pixels>MAX_TOTAL_PIXELS: raise ValueError("Expanded image dimensions exceed processing budget; split the ZIP into smaller batches.")
        if not slices: raise ValueError("No readable images found.")
    return slices,skipped

def to_gif(images, duration=180):
    if not images: raise ValueError("No frames.")
    frames=[ImageOps.contain(im.convert("RGB"),(400,400),RESAMPLE.BILINEAR) for im in images]
    canvases=[]
    for fr in frames:
        c=Image.new("RGB",(400,400)); c.paste(fr,((400-fr.width)//2,(400-fr.height)//2)); canvases.append(c)
    out=io.BytesIO()
    canvases[0].save(out,format="GIF",save_all=True,append_images=canvases[1:],duration=duration,loop=0)
    return out.getvalue()

def pixel_hash(image):
    gray=grayscale(image)
    return hashlib.sha256(np.asarray(gray.shape,dtype=np.int64).tobytes()+gray.tobytes()).hexdigest()

def mask_png(mask):
    out=io.BytesIO(); Image.fromarray(np.asarray(mask,dtype=np.uint8)*255).save(out,format="PNG")
    return out.getvalue()

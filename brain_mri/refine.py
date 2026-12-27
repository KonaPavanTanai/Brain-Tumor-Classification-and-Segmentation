"""Deterministic validation-selected mask refinement and augmentation."""
import numpy as np
from scipy import ndimage

def tta_transforms(mode):
    return {"identity":("identity",),"hflip":("identity","hflip"),"vflip":("identity","vflip"),
            "flip4":("identity","hflip","vflip","hvflip")}[mode]

def apply_transform(x,t):
    if t=="hflip":return x[:,:,::-1,:].copy()
    if t=="vflip":return x[:,::-1,:,:].copy()
    if t=="hvflip":return x[:,::-1,::-1,:].copy()
    return x

def refine_mask(mask,policy="none"):
    mask=np.asarray(mask,dtype=bool)
    if policy=="none" or not mask.any():return mask
    if policy in ("small_02","small_05","largest","small_02_fill"):
        cc,n=ndimage.label(mask);sizes=np.bincount(cc.ravel(),minlength=n+1);sizes[0]=0
        largest=int(sizes.argmax())
        if policy=="largest":mask=cc==largest
        else:
            ratio=.05 if policy=="small_05" else .02
            keep=sizes>=max(4,int(np.ceil(sizes[largest]*ratio)));keep[0]=False;mask=keep[cc]
    if policy in ("fill","small_02_fill"):mask=ndimage.binary_fill_holes(mask)
    return mask

"""Decode once into compact uint8 arrays; augment with paired TensorFlow operations."""
import numpy as np
import tensorflow as tf
from PIL import Image
from . import CLASSES,CLF_SIZE,SEG_SIZE
from .imaging import normalize,letterbox

def cache_rows(rows,seg):
    size=SEG_SIZE if seg else CLF_SIZE
    images=np.empty((len(rows),size,size,1),np.uint8)
    masks=np.empty_like(images) if seg else np.empty(len(rows),np.int32)
    for i,r in enumerate(rows):
        with Image.open(r["image"]) as im: a,g=letterbox(normalize(im),size)
        images[i,...,0]=a
        if seg:
            with Image.open(r["mask"]) as m:
                if m.size!=(g[-2],g[-1]): raise ValueError("Image/mask mismatch")
                mm,_=letterbox(m.convert("L"),size,mask=True)
            masks[i,...,0]=mm>0
        else: masks[i]=CLASSES.index(r["label"])
    return images,masks

def dataset(arr,batch,seg,train=False):
    x,y=arr
    ds=tf.data.Dataset.from_tensor_slices((x,y))
    if train: ds=ds.shuffle(len(x),seed=42,reshuffle_each_iteration=True)
    def prep(x,y):
        x=tf.cast(x,tf.float32)
        if seg:
            x=x/255.; y=tf.cast(y,tf.float32)
            if train:
                pair=tf.concat([x,y],axis=-1)
                pair=tf.image.random_flip_left_right(pair)
                pair=tf.pad(pair,[[8,8],[8,8],[0,0]])
                pair=tf.image.random_crop(pair,[SEG_SIZE,SEG_SIZE,2])
                x,y=pair[...,:1],pair[...,1:]
                x=tf.image.random_contrast(x,.85,1.15)
                x=tf.clip_by_value(x*tf.random.uniform([],.85,1.15),0.,1.)
        else: x=tf.repeat(x,3,axis=-1)
        return x,y
    return ds.map(prep,num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)

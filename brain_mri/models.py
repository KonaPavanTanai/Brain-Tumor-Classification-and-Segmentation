"""Keras architectures: ImageNet transfer learning and attention-residual U-Net."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from . import CLASSES, CLF_SIZE, SEG_SIZE

def classifier(pretrained=True):
    inp=keras.Input((CLF_SIZE,CLF_SIZE,3),name="mri_rgb")
    aug=keras.Sequential([
        layers.RandomRotation(0.035,fill_mode="constant"),
        layers.RandomTranslation(.035,.035,fill_mode="constant"),
        layers.RandomZoom(.05,.05,fill_mode="constant"),
        layers.RandomContrast(.12)
    ],name="augmentation")
    backbone=keras.applications.EfficientNetB0(include_top=False,weights="imagenet" if pretrained else None,
                                               input_shape=(CLF_SIZE,CLF_SIZE,3))
    backbone.trainable=False
    x=backbone(aug(inp),training=False)
    x=layers.GlobalAveragePooling2D()(x)
    x=layers.BatchNormalization()(x)
    x=layers.Dropout(.35)(x)
    x=layers.Dense(128,activation="swish")(x)
    x=layers.Dropout(.2)(x)
    out=layers.Dense(len(CLASSES),dtype="float32",name="logits")(x)
    return keras.Model(inp,out,name="efficientnet_mri"),backbone

def conv_block(x,f,drop=0):
    shortcut=layers.Conv2D(f,1,padding="same",use_bias=False)(x)
    shortcut=layers.BatchNormalization()(shortcut)
    h=layers.Conv2D(f,3,padding="same",use_bias=False,kernel_initializer="he_normal")(x)
    h=layers.BatchNormalization()(h); h=layers.Activation("relu")(h)
    h=layers.Conv2D(f,3,padding="same",use_bias=False,kernel_initializer="he_normal")(h)
    h=layers.BatchNormalization()(h)
    h=layers.Add()([h,shortcut]); h=layers.Activation("relu")(h)
    return layers.SpatialDropout2D(drop)(h) if drop else h

def gate(skip,decoder,f):
    a=layers.Conv2D(f,1,padding="same")(skip)
    b=layers.Conv2D(f,1,padding="same")(decoder)
    x=layers.Activation("relu")(layers.Add()([a,b]))
    x=layers.Conv2D(1,1,activation="sigmoid")(x)
    return layers.Multiply()([skip,x])

def attention_unet():
    inp=keras.Input((SEG_SIZE,SEG_SIZE,1),name="mri_gray")
    x=inp; skips=[]
    for f in (24,48,96,192):
        x=conv_block(x,f,.05 if f>=96 else 0); skips.append(x); x=layers.MaxPooling2D()(x)
    x=conv_block(x,384,.2)
    for f,skip in zip((192,96,48,24),reversed(skips)):
        x=layers.UpSampling2D(interpolation="bilinear")(x)
        x=layers.Conv2D(f,1,padding="same")(x)
        x=layers.Concatenate()([x,gate(skip,x,max(8,f//2))])
        x=conv_block(x,f)
    return keras.Model(inp,layers.Conv2D(1,1,activation="sigmoid",dtype="float32")(x),
                       name="attention_residual_unet")

@keras.utils.register_keras_serializable(package="BrainMRI")
def dice_loss(y_true,y_pred):
    y_true=tf.cast(y_true,tf.float32); y_pred=tf.cast(y_pred,tf.float32)
    inter=tf.reduce_sum(y_true*y_pred,axis=(1,2,3))
    total=tf.reduce_sum(y_true+y_pred,axis=(1,2,3))
    return 1-(2*inter+1e-6)/(total+1e-6)

@keras.utils.register_keras_serializable(package="BrainMRI")
def bce_dice(y_true,y_pred):
    bce=tf.reduce_mean(keras.losses.binary_crossentropy(y_true,y_pred),axis=(1,2))
    return bce+dice_loss(y_true,y_pred)

@keras.utils.register_keras_serializable(package="BrainMRI")
def hard_dice(y_true,y_pred):
    return 1-dice_loss(y_true,tf.cast(y_pred>=.5,tf.float32))

@keras.utils.register_keras_serializable(package="BrainMRI")
def hard_iou(y_true,y_pred):
    yt=tf.cast(y_true,tf.float32); yp=tf.cast(y_pred>=.5,tf.float32)
    inter=tf.reduce_sum(yt*yp,axis=(1,2,3))
    union=tf.reduce_sum(yt+yp-yt*yp,axis=(1,2,3))
    return (inter+1e-6)/(union+1e-6)

def baseline_classifier():
    """Shallow CNN ablation inspired by the reference; uses logits for shared evaluation."""
    inp=keras.Input((CLF_SIZE,CLF_SIZE,3),name="baseline_mri")
    x=layers.Rescaling(1./255)(inp)
    for f in (32,64):
        x=layers.Conv2D(f,3,activation="relu")(x); x=layers.MaxPooling2D()(x)
    x=layers.Flatten()(x); x=layers.Dense(128,activation="relu")(x)
    return keras.Model(inp,layers.Dense(4,dtype="float32")(x),name="shallow_cnn_baseline")

def baseline_unet():
    """Two-level vanilla U-Net ablation, no residual blocks or attention."""
    inp=keras.Input((SEG_SIZE,SEG_SIZE,1)); x=inp; skips=[]
    for f in (64,128):
        x=layers.Conv2D(f,3,activation="relu",padding="same")(x)
        skips.append(x); x=layers.MaxPooling2D()(x)
    x=layers.Conv2D(256,3,activation="relu",padding="same")(x)
    for f,skip in zip((128,64),reversed(skips)):
        x=layers.UpSampling2D()(x); x=layers.Concatenate()([x,skip])
        x=layers.Conv2D(f,3,activation="relu",padding="same")(x)
    return keras.Model(inp,layers.Conv2D(1,1,activation="sigmoid",dtype="float32")(x),name="vanilla_unet_baseline")

"""Second-generation transfer-learning architectures."""
from tensorflow import keras
from tensorflow.keras import layers
from . import CLF_SIZE,SEG_SIZE,CLASSES
from .models import conv_block,gate

def classifier_v2(pretrained=True):
    x=inp=keras.Input((CLF_SIZE,CLF_SIZE,3),name="mri_rgb")
    x=keras.Sequential([layers.RandomFlip("horizontal"),layers.RandomRotation(.04,fill_mode="constant"),
        layers.RandomTranslation(.04,.04,fill_mode="constant"),layers.RandomZoom(.08,fill_mode="constant"),
        layers.RandomContrast(.15)],name="augmentation")(x)
    encoder=keras.applications.EfficientNetV2B0(include_top=False,weights="imagenet" if pretrained else None,
                                             input_shape=(CLF_SIZE,CLF_SIZE,3),include_preprocessing=True)
    encoder=keras.Model(encoder.input,encoder.output,name="mri_encoder")
    encoder.trainable=False; x=encoder(x,training=False)
    x=layers.Concatenate()([layers.GlobalAveragePooling2D()(x),layers.GlobalMaxPooling2D()(x)])
    x=layers.BatchNormalization()(x); x=layers.Dropout(.35)(x)
    x=layers.Dense(256,activation="swish",kernel_regularizer=keras.regularizers.l2(2e-5))(x)
    x=layers.Dropout(.35)(x)
    return keras.Model(inp,layers.Dense(len(CLASSES),dtype="float32",name="logits")(x),name="efficientnetv2_mri")

def segmenter_v2(pretrained=True):
    inp=keras.Input((SEG_SIZE,SEG_SIZE,1),name="mri_gray")
    rgb=layers.Concatenate()([inp,inp,inp]); rgb=layers.Rescaling(255.0)(rgb)
    base=keras.applications.EfficientNetB0(include_top=False,weights="imagenet" if pretrained else None,input_shape=(SEG_SIZE,SEG_SIZE,3))
    skips=["block2a_expand_activation","block3a_expand_activation","block4a_expand_activation","block6a_expand_activation","top_activation"]
    encoder=keras.Model(base.input,[base.get_layer(n).output for n in skips],name="mri_encoder")
    encoder.trainable=False; *features,x=encoder(rgb,training=False)
    x=layers.Conv2D(192,1,padding="same",activation="swish")(x)
    for f,skip in zip((128,96,48,24),reversed(features)):
        x=layers.UpSampling2D(interpolation="bilinear")(x)
        x=layers.Conv2D(f,1,padding="same")(x)
        skip=layers.Conv2D(f,1,padding="same")(skip)
        x=conv_block(layers.Concatenate()([x,gate(skip,x,max(8,f//2))]),f)
    x=layers.UpSampling2D(interpolation="bilinear")(x)
    x=layers.Concatenate()([x,inp])
    x=conv_block(x,16)
    return keras.Model(inp,layers.Conv2D(1,1,activation="sigmoid",dtype="float32",name="mask")(x),name="pretrained_attention_unet")

def unfreeze(model,last=None):
    encoder=model.get_layer("mri_encoder")
    encoder.trainable=True
    for i,l in enumerate(encoder.layers):
        l.trainable=(last is None or i>=len(encoder.layers)-last) and not isinstance(l,keras.layers.BatchNormalization)

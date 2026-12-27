"""Class-specific Grad-CAM for the actual V3 differentiable hybrid classifier.

The exported Keras graph contains both convolutional encoders, spatial pooling,
PCA, differentiable RBF kernel and margin outputs. Differentiate the selected
class margin through the *whole* saved classifier, not a separate substitute.
"""
from dataclasses import dataclass
import numpy as np
from PIL import Image
from . import CLASSES, CLF_SIZE
from .imaging import preprocess, normalize

@dataclass
class GradCAM:
    heatmap: np.ndarray
    heatmap_image: Image.Image
    overlay: Image.Image
    class_index: int
    logits: np.ndarray
    branch_shapes: tuple
    has_positive_evidence: bool

def build_gradcam_model(classifier):
    """Use the real outer-graph inputs to the two global-average-pooling layers."""
    from tensorflow import keras
    pools = [layer for layer in classifier.layers
             if isinstance(layer, keras.layers.GlobalAveragePooling2D)]
    if len(pools) != 2:
        raise ValueError("Grad-CAM expects the V3 two-encoder classifier. Check the classification model file.")
    maps = [layer.input for layer in pools]
    if any(len(t.shape) != 4 for t in maps):
        raise ValueError("The classifier's convolutional feature maps are unavailable.")
    return keras.Model(classifier.inputs, [*maps, classifier.output], name="v3_gradcam")

def _class_maps(grad_model, image_batch, class_index):
    import tensorflow as tf
    x = tf.convert_to_tensor(image_batch, dtype=tf.float32)
    # The encoders and margin head are frozen. Watching inputs explicitly
    # records the forward path even when no trainable variables are present.
    with tf.GradientTape() as tape:
        tape.watch(x)
        *features, logits = grad_model(x, training=False)
        score = tf.cast(logits[:, class_index], tf.float32)
    gradients = tape.gradient(score, features)
    result = []
    for f, g in zip(features, gradients):
        if g is None:
            raise RuntimeError("Class margin is disconnected from a convolutional feature map.")
        f = tf.cast(f, tf.float32)
        g = tf.cast(g, tf.float32)
        weights = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * f, axis=-1))[0]
        value = cam.numpy()
        if not np.isfinite(value).all():
            raise RuntimeError("Grad-CAM returned non-finite values.")
        result.append(value)
    raw_logits = logits.numpy()[0]
    if not np.isfinite(raw_logits).all():
        raise RuntimeError("The classifier returned non-finite margins.")
    return result, raw_logits

def _restore_cam(cam, geometry):
    """Map continuous attention at model resolution into native image coordinates."""
    left, top, rw, rh, w, h = geometry
    canvas = Image.fromarray(np.asarray(cam, dtype=np.float32)).resize(
        (CLF_SIZE, CLF_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(canvas.crop((left, top, left+rw, top+rh)).resize(
        (w, h), Image.Resampling.BILINEAR), dtype=np.float32)

def heatmap_images(image, heatmap):
    """Blue-to-yellow/red sequential evidence color map; zero evidence stays uncolored on overlay."""
    heatmap = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    stops = np.array([0.0, 0.22, 0.45, 0.68, 0.86, 1.0])
    colors = np.array([[8, 19, 61], [23, 77, 155], [12, 173, 190],
                       [252, 217, 64], [247, 107, 36], [196, 24, 40]], dtype=np.float32)
    rgb = np.stack([np.interp(heatmap, stops, colors[:, i]) for i in range(3)], axis=-1)
    base = np.asarray(normalize(image).convert("RGB"), dtype=np.float32)
    strength = (0.65 * heatmap)[..., None]
    blended = base * (1.0 - strength) + rgb * strength
    return (Image.fromarray(np.uint8(np.clip(rgb, 0, 255))),
            Image.fromarray(np.uint8(np.clip(blended, 0, 255))))

def explain(grad_model, image, class_index, use_hflip=False):
    """Compute separate branch CAMs, sum positive evidence and normalize for display.

    The map is class-specific, coarse, relative within this image and not a
    segmentation or a calibrated probability. No synthetic attention is used.
    """
    if not 0 <= int(class_index) < len(CLASSES):
        raise ValueError("Invalid classification class index.")
    x, geometry = preprocess(image, CLF_SIZE)
    cams, logits = _class_maps(grad_model, x[None], int(class_index))
    if use_hflip:
        flipped, flipped_logits = _class_maps(grad_model, x[None, :, ::-1, :].copy(), int(class_index))
        cams = [(a + b[:, ::-1]) / 2.0 for a, b in zip(cams, flipped)]
        logits = (logits + flipped_logits) / 2.0
    # Sum in input coordinates before a single shared normalization. Do not
    # independently scale the two encoder maps and imply equal contribution.
    combined = np.sum([_restore_cam(c, geometry) for c in cams], axis=0, dtype=np.float32)
    combined = np.maximum(combined, 0.0)
    maximum = float(combined.max())
    positive = maximum > 0 and np.isfinite(maximum)
    heatmap = combined / maximum if positive else np.zeros_like(combined)
    heatmap_image, blended = heatmap_images(image, heatmap)
    return GradCAM(heatmap, heatmap_image, blended, int(class_index), logits,
                   tuple(tuple(c.shape) for c in cams), positive)

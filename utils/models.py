"""Arsitektur Custom CNN dan DenseNet121.

Keduanya berupa model fungsional "datar" dengan lapisan `logits` sebelum
softmax, yang dipakai untuk menghitung Grad-CAM.
"""
import tensorflow as tf
from tensorflow.keras import layers

import config


def _conv_block(x, filters, index, dropout):
    for part in ("a", "b"):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_initializer="he_normal", name=f"conv{index}{part}")(x)
        x = layers.BatchNormalization(name=f"bn{index}{part}")(x)
        x = layers.ReLU(name=f"relu{index}{part}")(x)
    x = layers.MaxPooling2D(name=f"pool{index}")(x)
    return layers.Dropout(dropout, name=f"drop{index}")(x)


def _head(x):
    logits = layers.Dense(len(config.CLASS_NAMES), name="logits")(x)
    return layers.Softmax(name="predictions")(logits)


def build_custom_cnn(image_size):
    """Empat blok (Conv-BN-ReLU x2, MaxPooling, Dropout) lalu klasifier padat."""
    inputs = layers.Input((image_size, image_size, 3))
    x = inputs
    for index, (filters, dropout) in enumerate([(32, 0.1), (64, 0.15), (128, 0.2), (256, 0.25)], 1):
        x = _conv_block(x, filters, index, dropout)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, use_bias=False, kernel_initializer="he_normal", name="fc")(x)
    x = layers.BatchNormalization(name="fc_bn")(x)
    x = layers.ReLU(name="fc_relu")(x)
    x = layers.Dropout(0.4, name="fc_drop")(x)
    return tf.keras.Model(inputs, _head(x), name="custom_cnn")


def build_densenet121(image_size, weights="imagenet"):
    """DenseNet121 pretrained; seluruh backbone dibekukan untuk feature extraction."""
    base = tf.keras.applications.DenseNet121(
        include_top=False, weights=weights, input_shape=(image_size, image_size, 3))
    for layer in base.layers:
        layer.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.3, name="head_drop")(x)
    return tf.keras.Model(base.input, _head(x), name="densenet121")


def unfreeze_last_layers(model, count):
    """Buka `count` lapisan terakhir backbone untuk fine-tuning.

    BatchNormalization tetap beku agar statistik ImageNet tidak rusak.
    """
    names = [layer.name for layer in model.layers]
    backbone = model.layers[: names.index("gap")]
    for layer in backbone[-count:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

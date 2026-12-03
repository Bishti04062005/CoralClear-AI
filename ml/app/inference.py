from functools import lru_cache
from io import BytesIO
from pathlib import Path

import os
import streamlit as st
from huggingface_hub import hf_hub_download

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image


ML_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ML_DIR / "models"

# Private Hugging Face model repository
HF_REPO_ID = "Ahana04062005/CoralClear-AI-Private-Models"

IMAGE_SIZE = (224, 224)


MODEL_CONFIG = {
    "Stage 1": {
        "file": "coral_efficientnetb0_stage1.keras",
        "threshold": 0.45,
        "preprocessing": "standard",
    },
    "Stage 2": {
        "file": "coral_efficientnetb0_stage2.keras",
        "threshold": 0.35,
        "preprocessing": "standard",
    },
    "A1": {
        "file": "coral_efficientnetb0_ablation_no_augmentation.keras",
        "threshold": 0.58,
        "preprocessing": "a1",
    },
    "A2": {
        "file": "coral_efficientnetb0_A2_frozen_no_augmentation.keras",
        "threshold": 0.51,
        "preprocessing": "a2",
    },
    "E1 - CLAHE": {
        "file": "coral_efficientnetb0_E1_CLAHE.keras",
        "threshold": 0.47,
        "preprocessing": "e1",
    },
    "E2 - LAB": {
        "file": "coral_efficientnetb0_E2_LAB.keras",
        "threshold": 0.45,
        "preprocessing": "e2",
    },
    "E3 - DCP": {
        "file": "coral_efficientnetb0_E3_DCP.keras",
        "threshold": 0.39,
        "preprocessing": "e3",
    },
}


@lru_cache(maxsize=7)
def load_model(model_name):
    """Load and cache a trained model from local storage or private Hugging Face."""
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unknown model: {model_name}")

    filename = MODEL_CONFIG[model_name]["file"]
    local_path = MODEL_DIR / filename

    if local_path.is_file():
        model_path = str(local_path)

    else:
        token = os.getenv("HF_TOKEN")

        if not token:
            try:
                token = st.secrets.get("HF_TOKEN")
            except Exception:
                token = None

        if not token:
            raise RuntimeError(
                "Model checkpoint is unavailable locally. "
                "Configure HF_TOKEN in Streamlit Secrets."
            )

        model_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="model",
            token=token,
        )

    model = tf.keras.models.load_model(model_path, compile=False)

    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError(f"Unexpected input shape for {model_name}")

    if model.output_shape[-1] != 1:
        raise ValueError(f"Unexpected output shape for {model_name}")

    return model

def decode_original_image(image_bytes):
    """Decode uploaded image as RGB."""
    image = Image.open(BytesIO(image_bytes))
    image.load()
    return image.convert("RGB")


def tensorflow_resize(image_bytes):
    """Original TensorFlow decode and bilinear resize pipeline."""
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image.numpy().astype(np.uint8)


def preprocess_standard(image_bytes):
    """Stage 1 and Stage 2 preprocessing."""
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image.numpy().astype(np.float32)


def preprocess_a1(image_bytes):
    """A1: PIL RGB resize using bilinear interpolation."""
    image = decode_original_image(image_bytes)
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def preprocess_a2(image_bytes):
    """A2: PIL resize, JPEG quality 95, decode and TF resize."""
    image = decode_original_image(image_bytes)
    image = image.resize(IMAGE_SIZE)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    jpeg_bytes = buffer.getvalue()

    decoded = tf.io.decode_jpeg(jpeg_bytes, channels=3)
    decoded = tf.image.resize(
        decoded,
        IMAGE_SIZE,
        antialias=True
    )

    return decoded.numpy().astype(np.float32)


def preprocess_e1(image_bytes):
    """E1: CLAHE applied to the L channel in LAB color space."""
    image = tensorflow_resize(image_bytes)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )
    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced_rgb.astype(np.float32)


def preprocess_e2(image_bytes):
    """E2: LAB color correction."""
    image = tensorflow_resize(image_bytes)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab_float = lab.astype(np.float32)

    l_channel = lab_float[:, :, 0]
    a_channel = lab_float[:, :, 1]
    b_channel = lab_float[:, :, 2]

    mean_a = np.mean(a_channel)
    mean_b = np.mean(b_channel)

    corrected_a = a_channel - 0.15 * (mean_a - 128.0)
    corrected_b = b_channel - 0.15 * (mean_b - 128.0)

    corrected_a = np.clip(corrected_a, 0, 255)
    corrected_b = np.clip(corrected_b, 0, 255)

    corrected_lab = np.stack(
        [l_channel, corrected_a, corrected_b],
        axis=-1
    ).astype(np.uint8)

    corrected_rgb = cv2.cvtColor(
        corrected_lab,
        cv2.COLOR_LAB2RGB
    )

    return corrected_rgb.astype(np.float32)


def calculate_dark_channel(image, patch_size=15):
    minimum = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (patch_size, patch_size)
    )
    return cv2.erode(minimum, kernel)


def preprocess_e3(image_bytes):
    """E3: Dark Channel Prior using the original BGR pipeline."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode image for E3 preprocessing.")

    image = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    image_float = image.astype(np.float32) / 255.0

    dark = calculate_dark_channel(image_float, patch_size=15)

    total_pixels = dark.size
    number_pixels = max(1, int(total_pixels * 0.001))

    flat_dark = dark.reshape(-1)
    flat_image = image_float.reshape(-1, 3)

    indices = np.argsort(flat_dark)[-number_pixels:]
    candidates = flat_image[indices]

    atmospheric_light = candidates[
        np.argmax(np.sum(candidates, axis=1))
    ]
    atmospheric_light = np.maximum(
        atmospheric_light,
        1e-3
    )

    normalized = image_float / atmospheric_light
    dark_normalized = calculate_dark_channel(
        normalized,
        patch_size=15
    )

    transmission = 1.0 - 0.75 * dark_normalized
    transmission = np.clip(transmission, 0.25, 1.0)

    recovered = np.empty_like(image_float)

    for channel in range(3):
        recovered[:, :, channel] = (
            (image_float[:, :, channel] - atmospheric_light[channel])
            / transmission
            + atmospheric_light[channel]
        )

    recovered = np.clip(recovered, 0.0, 1.0)
    recovered_bgr = (recovered * 255.0).astype(np.uint8)

    # The original DCP pipeline produces BGR output.
    # Convert to RGB before passing it to the Keras model.
    recovered_rgb = cv2.cvtColor(
        recovered_bgr,
        cv2.COLOR_BGR2RGB
    )

    return recovered_rgb.astype(np.float32)


PREPROCESSORS = {
    "standard": preprocess_standard,
    "a1": preprocess_a1,
    "a2": preprocess_a2,
    "e1": preprocess_e1,
    "e2": preprocess_e2,
    "e3": preprocess_e3,
}


def predict_one(image_bytes, model_name):
    """Predict bleaching probability using one selected model."""
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unknown model: {model_name}")

    config = MODEL_CONFIG[model_name]
    preprocess = PREPROCESSORS[config["preprocessing"]]

    image_array = preprocess(image_bytes)
    input_batch = np.expand_dims(image_array, axis=0)

    model = load_model(model_name)
    probability = float(
        model.predict(input_batch, verbose=0)[0][0]
    )

    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("Model returned an invalid probability.")

    threshold = config["threshold"]
    is_bleached = probability >= threshold

    return {
        "model": model_name,
        "bleaching_probability": probability,
        "healthy_probability": 1.0 - probability,
        "threshold": threshold,
        "prediction": "Bleached CORAL" if is_bleached else "Healthy CORAL",
        "class_id": 1 if is_bleached else 0,
        "decision": "Bleached" if is_bleached else "Healthy",
    }


def predict_all(image_bytes):
    """Run all seven models independently on the same uploaded image."""
    results = []

    for model_name in MODEL_CONFIG:
        results.append(predict_one(image_bytes, model_name))

    return results

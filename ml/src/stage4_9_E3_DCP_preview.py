
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ============================================================
# CORALCLEAR AI - E3 DARK CHANNEL PRIOR PREVIEW
# ============================================================

PROJECT_ROOT = Path.cwd()

MANIFEST_PATH = (
    PROJECT_ROOT / "ml" / "experiments" /
    "E2_LAB" / "manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "ml" / "experiments" /
    "E3_DCP" / "previews"
)

PATCH_SIZE = 15
OMEGA = 0.75
MIN_TRANSMISSION = 0.25

RANDOM_STATE = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. DARK CHANNEL ESTIMATION
# ============================================================

def calculate_dark_channel(image, patch_size=15):

    min_channel = np.min(image, axis=2)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (patch_size, patch_size)
    )

    dark_channel = cv2.erode(
        min_channel,
        kernel
    )

    return dark_channel


# ============================================================
# 2. ATMOSPHERIC LIGHT ESTIMATION
# ============================================================

def estimate_atmospheric_light(image, dark_channel):

    height, width = dark_channel.shape

    total_pixels = height * width

    number_of_pixels = max(
        int(total_pixels * 0.001),
        1
    )

    dark_flat = dark_channel.reshape(-1)

    image_flat = image.reshape(-1, 3)

    indices = np.argpartition(
        dark_flat,
        -number_of_pixels
    )[-number_of_pixels:]

    brightest_index = indices[
        np.argmax(
            np.sum(image_flat[indices], axis=1)
        )
    ]

    atmospheric_light = image_flat[brightest_index]

    return np.maximum(
        atmospheric_light,
        1e-3
    )


# ============================================================
# 3. TRANSMISSION ESTIMATION
# ============================================================

def estimate_transmission(
    image,
    atmospheric_light,
    omega=0.75,
    patch_size=15
):

    normalized_image = image / atmospheric_light

    dark_channel = calculate_dark_channel(
        normalized_image,
        patch_size
    )

    transmission = 1 - omega * dark_channel

    return np.clip(
        transmission,
        MIN_TRANSMISSION,
        1.0
    )


# ============================================================
# 4. IMAGE RECOVERY
# ============================================================

def recover_image(
    image,
    atmospheric_light,
    transmission
):

    recovered = np.empty_like(image)

    for channel in range(3):

        recovered[:, :, channel] = (
            image[:, :, channel] -
            atmospheric_light[channel]
        ) / transmission + atmospheric_light[channel]

    recovered = np.clip(
        recovered,
        0,
        1
    )

    return recovered


# ============================================================
# 5. COMPLETE DCP PROCESSING
# ============================================================

def apply_dcp(image_bgr):

    image = image_bgr.astype(
        np.float32
    ) / 255.0

    dark_channel = calculate_dark_channel(
        image,
        PATCH_SIZE
    )

    atmospheric_light = estimate_atmospheric_light(
        image,
        dark_channel
    )

    transmission = estimate_transmission(
        image,
        atmospheric_light,
        OMEGA,
        PATCH_SIZE
    )

    recovered = recover_image(
        image,
        atmospheric_light,
        transmission
    )

    recovered_bgr = (
        recovered * 255
    ).astype(np.uint8)

    return recovered_bgr


# ============================================================
# 6. LOAD ORIGINAL IMAGE MANIFEST
# ============================================================

print("=" * 60)
print("CORALCLEAR AI - E3 DCP PREVIEW")
print("=" * 60)

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(
        f"Manifest not found: {MANIFEST_PATH}"
    )

df = pd.read_csv(MANIFEST_PATH)

required_columns = {
    "split",
    "label",
    "class_name",
    "source_path"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Manifest must contain: {required_columns}"
    )

# Use original training images, not enhanced E2 images.
train_df = df[
    df["split"].astype(str).str.lower() == "train"
].copy()

print("\nOriginal training images:", len(train_df))


# ============================================================
# 7. SELECT THREE IMAGES PER CLASS
# ============================================================

selected_images = []

for label, class_name in [
    (0, "Healthy"),
    (1, "Bleached")
]:

    class_df = train_df[
        train_df["label"] == label
    ]

    if len(class_df) < 3:
        raise ValueError(
            f"Not enough images for {class_name}"
        )

    samples = class_df.sample(
        n=3,
        random_state=RANDOM_STATE
    )

    for _, row in samples.iterrows():

        selected_images.append({
            "label": label,
            "class_name": class_name,
            "source_path": row["source_path"]
        })


# ============================================================
# 8. PROCESS AND SAVE PREVIEWS
# ============================================================

print("\nProcessing six original images...\n")

for index, item in enumerate(
    selected_images,
    start=1
):

    source_path = Path(
        str(item["source_path"])
    )

    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    if not source_path.exists():
        raise FileNotFoundError(
            f"Original image not found: {source_path}"
        )

    original = cv2.imread(
        str(source_path)
    )

    if original is None:
        raise ValueError(
            f"Could not read image: {source_path}"
        )

    original = cv2.resize(
        original,
        (224, 224)
    )

    enhanced = apply_dcp(original)

    # Side-by-side comparison
    comparison = np.hstack([
        original,
        enhanced
    ])

    cv2.putText(
        comparison,
        "Original",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        comparison,
        "DCP Enhanced",
        (234, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    output_name = (
        f"E3_{index}_{item['class_name']}.jpg"
    )

    output_path = OUTPUT_DIR / output_name

    cv2.imwrite(
        str(output_path),
        comparison
    )

    print(
        f"{index}/6 | {item['class_name']} | "
        f"Saved: {output_path}"
    )


print("\n" + "=" * 60)
print("E3 DCP PREVIEW COMPLETED")
print("=" * 60)

print("\nPreview directory:")
print(OUTPUT_DIR)

print("\nSix images processed.")
print("Original dataset remains unchanged.")
print("Full dataset generation has NOT started.")

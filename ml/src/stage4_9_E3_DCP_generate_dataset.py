
import os
import json
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd


# ============================================================
# CORALCLEAR AI - E3 DCP FULL DATASET GENERATION
# ============================================================

PROJECT_ROOT = Path.cwd()

SOURCE_MANIFEST = (
    PROJECT_ROOT
    / "ml"
    / "experiments"
    / "E2_LAB"
    / "manifest.csv"
)

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "ml"
    / "experiments"
    / "E3_DCP"
)

IMAGE_OUTPUT_DIR = EXPERIMENT_DIR / "images"

OUTPUT_MANIFEST = EXPERIMENT_DIR / "manifest.csv"

METADATA_PATH = EXPERIMENT_DIR / "dataset_metadata.json"


# ============================================================
# FROZEN DCP PARAMETERS
# ============================================================

IMAGE_SIZE = (224, 224)

PATCH_SIZE = 15
OMEGA = 0.75
MIN_TRANSMISSION = 0.25

EXPECTED_COUNTS = {
    "train": {
        "healthy": 4541,
        "bleached": 2751
    },
    "validation": {
        "healthy": 973,
        "bleached": 589
    },
    "test": {
        "healthy": 974,
        "bleached": 591
    }
}

CLASS_MAPPING = {
    0: "healthy",
    1: "bleached"
}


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
            image[:, :, channel]
            - atmospheric_light[channel]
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
# 6. RESOLVE ORIGINAL SOURCE PATH
# ============================================================

def resolve_source_path(source_path):

    source = Path(str(source_path))

    if source.is_absolute() and source.exists():
        return source

    candidate = PROJECT_ROOT / source

    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        f"Original source image not found: {source_path}"
    )


# ============================================================
# 7. VERIFY SOURCE MANIFEST
# ============================================================

print("=" * 65)
print("CORALCLEAR AI - E3 DCP FULL DATASET GENERATION")
print("=" * 65)

if not SOURCE_MANIFEST.exists():
    raise FileNotFoundError(
        f"Source manifest not found: {SOURCE_MANIFEST}"
    )

df = pd.read_csv(SOURCE_MANIFEST)

required_columns = {
    "split",
    "label",
    "class_name",
    "source_path"
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing manifest columns: {missing_columns}"
    )

df["split"] = (
    df["split"].astype(str).str.lower().str.strip()
)

df["label"] = pd.to_numeric(
    df["label"],
    errors="raise"
).astype(int)

if not set(df["split"].unique()).issubset(
    {"train", "validation", "test"}
):
    raise ValueError("Unexpected dataset split found.")

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected class label found.")

if df["source_path"].isna().any():
    raise ValueError("Missing source image paths found.")

if df["source_path"].duplicated().any():
    raise ValueError("Duplicate source paths found.")

# Validate the original dataset distribution.
for split, class_counts in EXPECTED_COUNTS.items():

    split_df = df[df["split"] == split]

    for label, class_name in CLASS_MAPPING.items():

        actual_count = int(
            (split_df["label"] == label).sum()
        )

        expected_count = class_counts[class_name]

        if actual_count != expected_count:
            raise ValueError(
                f"{split}/{class_name}: "
                f"expected {expected_count}, "
                f"found {actual_count}"
            )

print("\nOriginal manifest verified.")

print(f"Total source images: {len(df)}")

print("\nSource distribution:")

for split, class_counts in EXPECTED_COUNTS.items():

    print(
        f"{split}: "
        f"Healthy={class_counts['healthy']}, "
        f"Bleached={class_counts['bleached']}"
    )


# ============================================================
# 8. CREATE OUTPUT DIRECTORIES
# ============================================================

for split in ["train", "validation", "test"]:

    for class_name in ["healthy", "bleached"]:

        output_folder = (
            IMAGE_OUTPUT_DIR
            / split
            / class_name
        )

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 9. GENERATE COMPLETE DCP DATASET
# ============================================================

print("\nStarting DCP processing...")
print("Source: Original NOAA images")
print("Enhancement: Dark Channel Prior")
print("Output: E3_DCP/images/")
print("\nPlease wait. This may take some time.\n")

start_time = time.time()

generated_records = []

global_counter = 0
total_images = len(df)

for split in ["train", "validation", "test"]:

    split_df = df[
        df["split"] == split
    ].copy().reset_index(drop=True)

    print("\n" + "-" * 60)
    print(f"PROCESSING SPLIT: {split.upper()}")
    print("-" * 60)

    for _, row in split_df.iterrows():

        label = int(row["label"])

        class_name = CLASS_MAPPING[label]

        source_path = resolve_source_path(
            row["source_path"]
        )

        original = cv2.imread(
            str(source_path),
            cv2.IMREAD_COLOR
        )

        if original is None:
            raise ValueError(
                f"Could not read image: {source_path}"
            )

        original = cv2.resize(
            original,
            IMAGE_SIZE,
            interpolation=cv2.INTER_AREA
        )

        enhanced = apply_dcp(original)

        global_counter += 1

        # Unique filename prevents accidental collisions.
        filename = (
            f"E3_{global_counter:06d}_"
            f"{source_path.stem}.png"
        )

        output_path = (
            IMAGE_OUTPUT_DIR
            / split
            / class_name
            / filename
        )

        success = cv2.imwrite(
            str(output_path),
            enhanced
        )

        if not success:
            raise IOError(
                f"Could not save image: {output_path}"
            )

        generated_records.append({
            "split": split,
            "label": label,
            "class_name": class_name,
            "source_path": str(source_path),
            "output_path": str(
                output_path.relative_to(PROJECT_ROOT)
            )
        })

        if (
            global_counter % 250 == 0
            or global_counter == total_images
        ):

            percentage = (
                global_counter / total_images
            ) * 100

            print(
                f"Progress: {global_counter}/"
                f"{total_images} "
                f"({percentage:.1f}%)"
            )


# ============================================================
# 10. SAVE GENERATED MANIFEST
# ============================================================

generated_df = pd.DataFrame(
    generated_records
)

generated_df.to_csv(
    OUTPUT_MANIFEST,
    index=False
)


# ============================================================
# 11. VERIFY GENERATED DATASET
# ============================================================

print("\n" + "=" * 65)
print("E3 GENERATED DATASET VERIFICATION")
print("=" * 65)

for split, class_counts in EXPECTED_COUNTS.items():

    for class_name, expected_count in class_counts.items():

        folder = (
            IMAGE_OUTPUT_DIR
            / split
            / class_name
        )

        actual_count = len(
            list(folder.glob("*.png"))
        )

        print(
            f"{split}/{class_name}: "
            f"{actual_count}/{expected_count}"
        )

        if actual_count != expected_count:
            raise RuntimeError(
                f"Count mismatch in {split}/{class_name}"
            )

if len(generated_df) != 10419:
    raise RuntimeError(
        f"Expected 10419 manifest records, "
        f"found {len(generated_df)}"
    )

# Confirm all generated paths exist.
missing_outputs = [
    path
    for path in generated_df["output_path"]
    if not (PROJECT_ROOT / path).exists()
]

if missing_outputs:
    raise RuntimeError(
        f"{len(missing_outputs)} generated files are missing."
    )


# ============================================================
# 12. SAVE DATASET METADATA
# ============================================================

elapsed_time = time.time() - start_time

metadata = {
    "experiment": "E3_DCP",
    "method": "Dark Channel Prior Dehazing",
    "source_dataset": (
        "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"
    ),
    "source_manifest": str(SOURCE_MANIFEST),
    "input_source": "Original NOAA images",
    "total_images": len(generated_df),
    "image_size": list(IMAGE_SIZE),
    "parameters": {
        "patch_size": PATCH_SIZE,
        "omega": OMEGA,
        "minimum_transmission": MIN_TRANSMISSION
    },
    "class_mapping": {
        "0": "healthy",
        "1": "bleached"
    },
    "split_distribution": EXPECTED_COUNTS,
    "generated_at": datetime.now().isoformat(),
    "processing_time_seconds": round(
        elapsed_time,
        2
    ),
    "manifest": str(OUTPUT_MANIFEST)
}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("E3 DCP DATASET GENERATION COMPLETED")
print("=" * 65)

print(f"\nTotal images generated: {len(generated_df)}")

print("\nProcessing time:")
print(f"{elapsed_time / 60:.2f} minutes")

print("\nSaved artifacts:")
print("1. E3_DCP/manifest.csv")
print("2. E3_DCP/dataset_metadata.json")
print("3. E3_DCP/images/")

print("\nAll dataset counts verified.")
print("Original NOAA images remain unchanged.")
print("E1 and E2 experiments remain unchanged.")
print("No model training was performed.")

print("\nE3 dataset is ready for the next phase.")


import json
import csv
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from data_pipeline import load_split, IMAGE_SIZE


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path("ml/experiments/E2_LAB")
IMAGE_DIR = OUTPUT_DIR / "images"

CORRECTION_STRENGTH = 0.15
LAB_NEUTRAL_CENTER = 128.0

SPLITS = ["train", "validation", "test"]

CLASS_NAMES = {
    0: "healthy",
    1: "bleached"
}

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD AND RESIZE ORIGINAL IMAGE
# ============================================================

def load_original_image(image_path):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.uint8
    )

    return image.numpy()


# ============================================================
# E2 LAB CORRECTION
# ============================================================

def apply_lab_correction(image_rgb):

    lab = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    luminance = lab[:, :, 0].copy()
    channel_a = lab[:, :, 1].copy()
    channel_b = lab[:, :, 2].copy()

    mean_a = np.mean(channel_a)
    mean_b = np.mean(channel_b)

    corrected_a = (
        channel_a
        - CORRECTION_STRENGTH
        * (mean_a - LAB_NEUTRAL_CENTER)
    )

    corrected_b = (
        channel_b
        - CORRECTION_STRENGTH
        * (mean_b - LAB_NEUTRAL_CENTER)
    )

    corrected_a = np.clip(
        corrected_a, 0, 255
    )

    corrected_b = np.clip(
        corrected_b, 0, 255
    )

    corrected_lab = np.stack(
        [
            luminance,
            corrected_a,
            corrected_b
        ],
        axis=-1
    ).astype(np.uint8)

    corrected_rgb = cv2.cvtColor(
        corrected_lab,
        cv2.COLOR_LAB2RGB
    )

    return corrected_rgb


# ============================================================
# PROCESS ONE DATASET SPLIT
# ============================================================

def process_split(split_name):

    print("\n" + "=" * 60)
    print(f"PROCESSING: {split_name.upper()}")
    print("=" * 60)

    image_paths, labels = load_split(split_name)

    print("Images found:", len(image_paths))

    split_records = []

    healthy_count = 0
    bleached_count = 0

    for index, (source_path, label) in enumerate(
        zip(image_paths, labels)
    ):

        label = int(label)

        class_name = CLASS_NAMES[label]

        # Separate folders for each class
        output_folder = (
            IMAGE_DIR
            / split_name
            / class_name
        )

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        # Unique deterministic filename
        filename = f"{index:05d}.png"

        output_path = output_folder / filename

        # Load original image
        original = load_original_image(
            source_path
        )

        # Apply E2 LAB correction
        corrected = apply_lab_correction(
            original
        )

        # Save corrected image
        success = cv2.imwrite(
            str(output_path),
            cv2.cvtColor(
                corrected,
                cv2.COLOR_RGB2BGR
            )
        )

        if not success:
            raise RuntimeError(
                f"Could not save image: {output_path}"
            )

        split_records.append({
            "split": split_name,
            "label": label,
            "class_name": class_name,
            "source_path": str(source_path),
            "output_path": str(output_path)
        })

        if label == 0:
            healthy_count += 1
        else:
            bleached_count += 1

        if (
            (index + 1) % 500 == 0
            or index + 1 == len(image_paths)
        ):
            print(
                f"Processed {index + 1}/{len(image_paths)}"
            )

    print(f"\n{split_name} completed.")
    print("Healthy images:", healthy_count)
    print("Bleached images:", bleached_count)

    return split_records


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E2 FULL LAB DATASET GENERATION")
    print("=" * 60)

    all_records = []

    split_summary = {}

    for split_name in SPLITS:

        records = process_split(split_name)

        all_records.extend(records)

        split_summary[split_name] = {
            "total": len(records),
            "healthy": sum(
                r["label"] == 0 for r in records
            ),
            "bleached": sum(
                r["label"] == 1 for r in records
            )
        }

    # Save manifest
    manifest_path = OUTPUT_DIR / "manifest.csv"

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "label",
                "class_name",
                "source_path",
                "output_path"
            ]
        )

        writer.writeheader()
        writer.writerows(all_records)

    # Save metadata
    metadata = {
        "experiment": "E2_LAB",
        "method": "Partial LAB chromaticity correction",
        "correction_strength": CORRECTION_STRENGTH,
        "neutral_center": LAB_NEUTRAL_CENTER,
        "preserved_channel": "L",
        "corrected_channels": ["A", "B"],
        "image_size": list(IMAGE_SIZE),
        "total_images": len(all_records),
        "split_summary": split_summary
    }

    metadata_path = (
        OUTPUT_DIR / "dataset_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("E2 DATASET GENERATION COMPLETED")
    print("=" * 60)

    for split_name, summary in split_summary.items():

        print(
            f"{split_name}: {summary['total']} images | "
            f"Healthy: {summary['healthy']} | "
            f"Bleached: {summary['bleached']}"
        )

    print("\nTotal processed:", len(all_records))
    print("Image directory:", IMAGE_DIR)
    print("Manifest:", manifest_path)
    print("Metadata:", metadata_path)

    print("\nOriginal images were not modified.")
    print("Existing models were not modified.")


if __name__ == "__main__":
    main()


import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from data_pipeline import load_split, IMAGE_SIZE


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path("ml/experiments/E1_CLAHE")

IMAGE_DIR = OUTPUT_DIR / "images"

IMAGE_SIZE = (224, 224)

CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)

SPLITS = ["train", "validation", "test"]

CLASS_NAMES = {
    0: "Healthy Hard Coral",
    1: "Bleached Hard Coral"
}

EXPECTED_COUNTS = {
    "train": 7292,
    "validation": 1562,
    "test": 1565
}


# ============================================================
# CREATE DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INITIALIZE CLAHE
# ============================================================

clahe = cv2.createCLAHE(
    clipLimit=CLIP_LIMIT,
    tileGridSize=TILE_GRID_SIZE
)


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
# APPLY CLAHE ON LAB LUMINANCE CHANNEL
# ============================================================

def apply_clahe(image_rgb):

    lab = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2LAB
    )

    luminance, channel_a, channel_b = cv2.split(lab)

    enhanced_luminance = clahe.apply(luminance)

    enhanced_lab = cv2.merge(
        [
            enhanced_luminance,
            channel_a,
            channel_b
        ]
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced_rgb


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(split_name, manifest_writer):

    print("\n" + "=" * 60)
    print(f"PROCESSING: {split_name.upper()}")
    print("=" * 60)

    image_paths, labels = load_split(split_name)

    total = len(image_paths)

    print(f"Images found: {total}")

    if split_name in EXPECTED_COUNTS:
        expected = EXPECTED_COUNTS[split_name]

        if total != expected:
            raise ValueError(
                f"{split_name}: expected {expected} images, "
                f"but found {total}"
            )

    class_counts = {
        0: 0,
        1: 0
    }

    for index, (image_path, label) in enumerate(
        zip(image_paths, labels)
    ):

        label = int(label)

        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown label: {label}")

        # Load original image
        original = load_original_image(image_path)

        # Apply CLAHE
        enhanced = apply_clahe(original)

        # Separate folders by split and class
        class_folder = (
            IMAGE_DIR
            / split_name
            / CLASS_NAMES[label].replace(" ", "_")
        )

        class_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        # Unique filename within the split
        filename = f"{index:05d}.png"

        output_path = class_folder / filename

        # OpenCV expects BGR for saving
        enhanced_bgr = cv2.cvtColor(
            enhanced,
            cv2.COLOR_RGB2BGR
        )

        success = cv2.imwrite(
            str(output_path),
            enhanced_bgr
        )

        if not success:
            raise RuntimeError(
                f"Could not save image: {output_path}"
            )

        # Record metadata
        manifest_writer.writerow([
            split_name,
            index,
            label,
            CLASS_NAMES[label],
            str(image_path),
            str(output_path)
        ])

        class_counts[label] += 1

        if (index + 1) % 500 == 0 or index + 1 == total:
            print(
                f"Processed {index + 1}/{total} images"
            )

    print(f"\n{split_name} completed.")

    print(
        f"Healthy images: {class_counts[0]}"
    )

    print(
        f"Bleached images: {class_counts[1]}"
    )

    return {
        "total": total,
        "healthy": class_counts[0],
        "bleached": class_counts[1]
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E1 FULL CLAHE DATASET GENERATION")
    print("=" * 60)

    manifest_path = OUTPUT_DIR / "manifest.csv"

    summary = {}

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "split",
            "image_index",
            "label",
            "class_name",
            "original_path",
            "enhanced_path"
        ])

        for split_name in SPLITS:

            summary[split_name] = process_split(
                split_name,
                writer
            )

    # Save experiment configuration and counts
    metadata = {
        "experiment": "E1_CLAHE",
        "method": "LAB luminance channel CLAHE",
        "clip_limit": CLIP_LIMIT,
        "tile_grid_size": list(TILE_GRID_SIZE),
        "image_size": list(IMAGE_SIZE),
        "class_mapping": {
            "0": "Healthy Hard Coral",
            "1": "Bleached Hard Coral"
        },
        "split_summary": summary,
        "manifest": str(manifest_path)
    }

    metadata_path = OUTPUT_DIR / "dataset_metadata.json"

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

    # Final verification
    total_processed = sum(
        values["total"]
        for values in summary.values()
    )

    print("\n" + "=" * 60)
    print("E1 DATASET GENERATION COMPLETE")
    print("=" * 60)

    for split_name, values in summary.items():

        print(
            f"{split_name}: "
            f"{values['total']} images | "
            f"Healthy: {values['healthy']} | "
            f"Bleached: {values['bleached']}"
        )

    print(f"\nTotal processed: {total_processed}")

    print(f"Image directory: {IMAGE_DIR}")
    print(f"Manifest: {manifest_path}")
    print(f"Metadata: {metadata_path}")

    print("\nOriginal images and trained models were not modified.")


if __name__ == "__main__":
    main()

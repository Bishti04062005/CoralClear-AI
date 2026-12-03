
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from data_pipeline import load_split, IMAGE_SIZE

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = Path("ml/experiments/E1_CLAHE")
PREVIEW_DIR = OUTPUT_DIR / "previews"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# CLAHE settings
CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)


# --------------------------------------------------
# CLAHE ENHANCEMENT
# --------------------------------------------------

def apply_clahe(image_rgb):
    """
    Apply CLAHE to the LAB luminance channel.
    Input: RGB image, uint8, shape (H, W, 3).
    Output: enhanced RGB image, uint8.
    """

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)

    luminance, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLIP_LIMIT,
        tileGridSize=TILE_GRID_SIZE
    )

    enhanced_luminance = clahe.apply(luminance)

    enhanced_lab = cv2.merge(
        [enhanced_luminance, channel_a, channel_b]
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced_rgb


# --------------------------------------------------
# LOAD ORIGINAL IMAGE
# --------------------------------------------------

def load_original_image(image_path):
    image = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.cast(image, tf.uint8).numpy()

    return image


# --------------------------------------------------
# SAVE ORIGINAL VS ENHANCED PREVIEWS
# --------------------------------------------------

def save_preview(original, enhanced, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(enhanced)
    axes[1].set_title("CLAHE Enhanced")
    axes[1].axis("off")

    fig.tight_layout()

    output_path = PREVIEW_DIR / filename

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved preview: {output_path}")


# --------------------------------------------------
# MAIN: INSPECT A SMALL SAMPLE FIRST
# --------------------------------------------------

def main():
    print("=" * 60)
    print("CORALCLEAR AI - E1 CLAHE PREPROCESSING")
    print("=" * 60)

    # Load the existing training split.
    # This step only inspects images; it does not train a model.
    image_paths, labels = load_split("train")

    print(f"Training images available: {len(image_paths)}")

    # Select up to 6 images from each class.
    selected = {0: [], 1: []}

    for path, label in zip(image_paths, labels):
        if len(selected[label]) < 6:
            selected[label].append((path, label))

        if all(len(selected[c]) >= 6 for c in selected):
            break

    summary = {
        "experiment": "E1_CLAHE",
        "clip_limit": CLIP_LIMIT,
        "tile_grid_size": list(TILE_GRID_SIZE),
        "image_size": list(IMAGE_SIZE),
        "preview_count": 0,
        "samples": []
    }

    for class_id in (0, 1):
        class_name = (
            "healthy" if class_id == 0 else "bleached"
        )

        for index, (path, label) in enumerate(selected[class_id]):
            original = load_original_image(path)
            enhanced = apply_clahe(original)

            filename = f"{class_name}_{index + 1}.png"

            save_preview(original, enhanced, filename)

            summary["samples"].append({
                "class_id": int(label),
                "class_name": class_name,
                "source_path": str(path),
                "preview": filename
            })

            summary["preview_count"] += 1

    metadata_path = OUTPUT_DIR / "experiment_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nE1 preview generation completed.")
    print(f"Preview folder: {PREVIEW_DIR}")
    print(f"Metadata: {metadata_path}")
    print("\nNo model was trained and no original image was modified.")


if __name__ == "__main__":
    main()


import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from data_pipeline import load_split, IMAGE_SIZE


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path("ml/experiments/E2_LAB")
PREVIEW_DIR = OUTPUT_DIR / "previews"

CORRECTION_STRENGTH = 0.15
LAB_NEUTRAL_CENTER = 128.0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD ORIGINAL IMAGE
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
# LAB COLOUR CAST CORRECTION
# ============================================================

def apply_lab_correction(image_rgb):

    # Convert RGB to LAB
    lab = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    luminance = lab[:, :, 0].copy()
    channel_a = lab[:, :, 1].copy()
    channel_b = lab[:, :, 2].copy()

    # Estimate global colour deviation
    mean_a = float(np.mean(channel_a))
    mean_b = float(np.mean(channel_b))

    deviation_a = mean_a - LAB_NEUTRAL_CENTER
    deviation_b = mean_b - LAB_NEUTRAL_CENTER

    # Apply conservative partial correction
    corrected_a = (
        channel_a -
        CORRECTION_STRENGTH * deviation_a
    )

    corrected_b = (
        channel_b -
        CORRECTION_STRENGTH * deviation_b
    )

    # Clip to valid 8-bit channel range
    corrected_a = np.clip(
        corrected_a, 0, 255
    )

    corrected_b = np.clip(
        corrected_b, 0, 255
    )

    # Preserve original luminance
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

    diagnostics = {
        "original_mean_a": mean_a,
        "original_mean_b": mean_b,
        "corrected_mean_a": float(np.mean(corrected_a)),
        "corrected_mean_b": float(np.mean(corrected_b))
    }

    return corrected_rgb, diagnostics


# ============================================================
# SAVE PREVIEW
# ============================================================

def save_preview(original, corrected, filename):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 5)
    )

    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(corrected)
    axes[1].set_title("E2 LAB Corrected")
    axes[1].axis("off")

    fig.tight_layout()

    output_path = PREVIEW_DIR / filename

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E2 LAB PREVIEW")
    print("=" * 60)

    image_paths, labels = load_split("train")

    print("Training images available:", len(image_paths))

    selected = {
        0: [],
        1: []
    }

    for path, label in zip(image_paths, labels):

        if len(selected[label]) < 6:
            selected[label].append((path, label))

        if all(
            len(selected[class_id]) >= 6
            for class_id in selected
        ):
            break

    summary = {
        "experiment": "E2_LAB",
        "method": "Partial LAB chromaticity correction",
        "correction_strength": CORRECTION_STRENGTH,
        "neutral_center": LAB_NEUTRAL_CENTER,
        "preserved_channel": "L",
        "corrected_channels": ["A", "B"],
        "preview_count": 0,
        "samples": []
    }

    for class_id in (0, 1):

        class_name = (
            "healthy" if class_id == 0 else "bleached"
        )

        for index, (path, label) in enumerate(
            selected[class_id]
        ):

            original = load_original_image(path)

            corrected, diagnostics = apply_lab_correction(
                original
            )

            filename = f"{class_name}_{index + 1}.png"

            save_preview(
                original,
                corrected,
                filename
            )

            summary["samples"].append({
                "class_id": int(label),
                "class_name": class_name,
                "source_path": str(path),
                "preview": filename,
                "diagnostics": diagnostics
            })

            summary["preview_count"] += 1

    metadata_path = (
        OUTPUT_DIR / "preview_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nE2 preview generation completed.")

    print("Preview folder:", PREVIEW_DIR)
    print("Metadata:", metadata_path)

    print("\nNo original images were modified.")
    print("No model was trained.")


if __name__ == "__main__":
    main()

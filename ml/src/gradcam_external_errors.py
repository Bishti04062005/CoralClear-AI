import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image


# ============================================================
# STAGE 4.5.4.4 — EXTERNAL GRAD-CAM ERROR ANALYSIS
# ============================================================

MODEL_PATH = Path(
    "ml/models/coral_efficientnetb0_stage2.keras"
)

MODEL_DIR = Path("ml/models")

EXTERNAL_DIR = Path(
    "ml/external_data/total_dataset"
)

OUTPUT_DIR = Path(
    "ml/gradcam/external_errors"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLD = 0.35

IMAGE_SIZE = (224, 224)


print("=" * 80)
print("STAGE 4.5.4.4 — EXTERNAL GRAD-CAM ERROR ANALYSIS")
print("=" * 80)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Stage 2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# IDENTIFY EFFICIENTNET BASE MODEL
# ============================================================

base_model = model.get_layer(
    "efficientnetb0"
)

print("\nEfficientNetB0 found.")


# ============================================================
# FIND TARGET GRAD-CAM LAYER
# ============================================================

target_layer = base_model.get_layer(
    "top_conv"
)

print(
    f"Grad-CAM target layer: "
    f"{target_layer.name}"
)

print(
    f"Target output shape: "
    f"{target_layer.output.shape}"
)


# ============================================================
# MODEL COMPONENTS
# ============================================================

global_pool = model.get_layer(
    "global_average_pooling"
)

dropout = model.get_layer(
    "dropout"
)

classifier = model.get_layer(
    "bleaching_probability"
)


# ============================================================
# BUILD GRAD-CAM MODEL
# ============================================================

grad_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=[
        target_layer.output,
        base_model.output
    ],
    name="external_gradcam_model"
)


# ============================================================
# LOAD SAVED EXTERNAL PREDICTIONS
# ============================================================

print("\nLoading external prediction results...")

probabilities = np.load(
    MODEL_DIR /
    "stage4_5_3_external_probabilities.npy"
)

labels = np.load(
    MODEL_DIR /
    "stage4_5_3_external_labels.npy"
)

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# ============================================================
# FIND EXTERNAL IMAGES
# ============================================================

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


image_paths = sorted(
    [
        p for p in EXTERNAL_DIR.rglob("*")
        if p.suffix.lower() in image_extensions
        and not p.name.lower().startswith("dead_")
    ]
)


if len(image_paths) != len(labels):

    raise RuntimeError(
        f"Image count mismatch: "
        f"{len(image_paths)} images vs "
        f"{len(labels)} labels"
    )


print(
    f"External binary images: "
    f"{len(image_paths)}"
)


# ============================================================
# CREATE METADATA TABLE
# ============================================================

records = []


for path, label, probability, prediction in zip(
    image_paths,
    labels,
    probabilities,
    predictions
):

    if label == 0 and prediction == 0:
        category = "TN"

    elif label == 0 and prediction == 1:
        category = "FP"

    elif label == 1 and prediction == 0:
        category = "FN"

    else:
        category = "TP"


    parts = path.stem.lower().split("_")

    if len(parts) >= 3:
        class_name = parts[0]
        source = parts[1]
    else:
        class_name = "unknown"
        source = "unknown"


    records.append({
        "path": str(path),
        "filename": path.name,
        "true_label": int(label),
        "prediction": int(prediction),
        "probability": float(probability),
        "category": category,
        "source": source,
        "class_name": class_name
    })


df = pd.DataFrame(records)


# ============================================================
# SELECT REPRESENTATIVE SAMPLES
# ============================================================

selected = []


def add_samples(category, source=None, n=2):

    subset = df[
        df["category"] == category
    ].copy()

    if source is not None:

        subset = subset[
            subset["source"] == source
        ]


    if len(subset) == 0:
        return


    # --------------------------------------------------------
    # For FP:
    # highest-confidence examples
    #
    # For FN:
    # lowest-confidence examples
    # --------------------------------------------------------

    if category == "FP":

        subset = subset.sort_values(
            "probability",
            ascending=False
        )

    elif category == "FN":

        subset = subset.sort_values(
            "probability",
            ascending=True
        )

    else:

        # Representative middle/high-confidence examples
        subset = subset.sort_values(
            "probability"
        )


    for _, row in subset.head(n).iterrows():

        selected.append(row.to_dict())


# High-confidence FP examples
add_samples("FP", "hbd", 2)
add_samples("FP", "bu", 2)

# High-confidence FN examples
add_samples("FN", "hbd", 2)
add_samples("FN", "bu", 2)

# Reference examples
add_samples("TP", "hbd", 1)
add_samples("TP", "bu", 1)

add_samples("TN", "hbd", 1)
add_samples("TN", "bu", 1)


selected_df = pd.DataFrame(selected)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

selected_df = (
    selected_df
    .drop_duplicates(
        subset=["path"]
    )
    .reset_index(drop=True)
)


print("\n" + "=" * 80)
print("SELECTED REPRESENTATIVE SAMPLES")
print("=" * 80)

print(
    selected_df[
        [
            "filename",
            "category",
            "source",
            "probability"
        ]
    ].to_string(index=False)
)


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def make_gradcam(image_array):

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    image_tensor = tf.expand_dims(
        image_tensor,
        axis=0
    )


    with tf.GradientTape() as tape:

        conv_outputs, base_output = grad_model(
            image_tensor,
            training=False
        )

        x = global_pool(
            base_output
        )

        x = dropout(
            x,
            training=False
        )

        prediction = classifier(x)

        bleaching_score = prediction[:, 0]


    gradients = tape.gradient(
        bleaching_score,
        conv_outputs
    )


    # Global average pooling of gradients
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )


    conv_outputs = conv_outputs[0]

    pooled_gradients = pooled_gradients[0]


    # Weight feature maps
    heatmap = tf.reduce_sum(
        conv_outputs *
        pooled_gradients[tf.newaxis, tf.newaxis, :],
        axis=-1
    )


    # ReLU
    heatmap = tf.maximum(
        heatmap,
        0
    )


    # Normalize
    max_value = tf.reduce_max(
        heatmap
    )


    heatmap = tf.where(
        max_value > 0,
        heatmap / max_value,
        heatmap
    )


    return heatmap.numpy()


# ============================================================
# IMAGE + HEATMAP + OVERLAY
# ============================================================

def create_visualization(
    image_path,
    heatmap,
    output_path
):

    original = Image.open(
        image_path
    ).convert("RGB")

    original = original.resize(
        IMAGE_SIZE
    )


    # --------------------------------------------------------
    # Heatmap
    # --------------------------------------------------------

    heatmap_img = Image.fromarray(
        np.uint8(
            heatmap * 255
        )
    )

    heatmap_img = heatmap_img.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )


    # Use matplotlib only for visualization
    import matplotlib.pyplot as plt


    plt.figure(
        figsize=(12, 4)
    )


    # --------------------------------------------------------
    # Original
    # --------------------------------------------------------

    plt.subplot(
        1,
        3,
        1
    )

    plt.imshow(
        original
    )

    plt.title(
        "Original"
    )

    plt.axis(
        "off"
    )


    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    plt.subplot(
        1,
        3,
        2
    )

    plt.imshow(
        heatmap_img,
        cmap="jet"
    )

    plt.title(
        "Grad-CAM"
    )

    plt.axis(
        "off"
    )


    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    plt.subplot(
        1,
        3,
        3
    )

    plt.imshow(
        original
    )

    plt.imshow(
        heatmap_img,
        cmap="jet",
        alpha=0.45
    )

    plt.title(
        "Overlay"
    )

    plt.axis(
        "off"
    )


    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# PROCESS SELECTED IMAGES
# ============================================================

metadata = []


print("\n" + "=" * 80)
print("GENERATING EXTERNAL GRAD-CAM VISUALIZATIONS")
print("=" * 80)


for index, row in selected_df.iterrows():

    image_path = Path(
        row["path"]
    )


    print(
        f"\n[{index + 1}/{len(selected_df)}] "
        f"{image_path.name}"
    )


    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        IMAGE_SIZE
    )


    image_array = np.asarray(
        image,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # Generate Grad-CAM
    # --------------------------------------------------------

    heatmap = make_gradcam(
        image_array
    )


    # --------------------------------------------------------
    # Output filename
    # --------------------------------------------------------

    filename = image_path.stem

    category = row["category"]

    source = row["source"]


    output_name = (
        f"{category}_"
        f"{source}_"
        f"{filename}_gradcam.png"
    )


    output_path = (
        OUTPUT_DIR /
        output_name
    )


    create_visualization(
        image_path,
        heatmap,
        output_path
    )


    metadata.append({

        "filename": image_path.name,

        "category": category,

        "source": source,

        "true_label": int(
            row["true_label"]
        ),

        "prediction": int(
            row["prediction"]
        ),

        "bleaching_probability": float(
            row["probability"]
        ),

        "gradcam_file": str(
            output_path
        )

    })


# ============================================================
# SAVE METADATA
# ============================================================

metadata_df = pd.DataFrame(
    metadata
)


metadata_csv = (
    OUTPUT_DIR /
    "external_gradcam_metadata.csv"
)


metadata_df.to_csv(
    metadata_csv,
    index=False
)


# JSON copy
metadata_json = (
    OUTPUT_DIR /
    "external_gradcam_metadata.json"
)


with open(
    metadata_json,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 80)
print("EXTERNAL GRAD-CAM COMPLETE")
print("=" * 80)

print(
    f"Visualizations generated: "
    f"{len(metadata)}"
)

print(
    f"\nOutput directory:"
)

print(
    OUTPUT_DIR
)

print(
    f"\nMetadata:"
)

print(
    metadata_csv
)

print(
    metadata_json
)
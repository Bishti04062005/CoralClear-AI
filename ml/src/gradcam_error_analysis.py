import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from data_pipeline import load_split


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "ml/models/coral_efficientnetb0_stage2.keras"

PROBABILITIES_PATH = "ml/models/stage2_test_probabilities.npy"

LABELS_PATH = "ml/models/stage2_test_labels.npy"

OUTPUT_DIR = "ml/gradcam/error_analysis"

THRESHOLD = 0.35

NUM_EXAMPLES = 5

IMAGE_SIZE = (224, 224)


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "Healthy Hard Coral",
    1: "Bleached Hard Coral"
}


# ============================================================
# START
# ============================================================

print("=" * 60)
print("STAGE 3.3 - GRAD-CAM ERROR ANALYSIS")
print("=" * 60)


# ============================================================
# LOAD STAGE 2 MODEL
# ============================================================

print("\nLoading Stage 2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Stage 2 model loaded successfully.")


# ============================================================
# FIND EFFICIENTNETB0
# ============================================================

base_model = model.get_layer(
    "efficientnetb0"
)

print("\nEfficientNetB0 found.")


# ============================================================
# FIND GRAD-CAM TARGET LAYER
# ============================================================

target_layer = base_model.get_layer(
    "top_conv"
)

print(
    "Grad-CAM layer:",
    target_layer.name
)

print(
    "Target layer output:",
    target_layer.output.shape
)


# ============================================================
# FIND CLASSIFIER LAYERS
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
# CREATE CONNECTED GRAD-CAM MODEL
# ============================================================
#
# IMPORTANT:
#
# We create the Grad-CAM model from the NESTED EfficientNetB0.
#
# Outputs:
#
#   1. top_conv feature maps
#   2. EfficientNetB0 final feature maps
#
# Both outputs originate from the SAME input graph.
#
# This prevents the "gradients = None" error.
# ============================================================

grad_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=[
        target_layer.output,
        base_model.output
    ],
    name="efficientnet_gradcam_model"
)

print("\nGrad-CAM model created successfully.")


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def make_gradcam_heatmap(image):

    # Add batch dimension
    image = tf.expand_dims(
        image,
        axis=0
    )

    # --------------------------------------------------------
    # Gradient calculation
    # --------------------------------------------------------

    with tf.GradientTape() as tape:

        # Get target convolutional features
        # and final EfficientNet features
        conv_outputs, base_output = grad_model(
            image,
            training=False
        )

        # ----------------------------------------------------
        # Pass EfficientNet output through classifier
        # ----------------------------------------------------

        x = global_pool(
            base_output
        )

        x = dropout(
            x,
            training=False
        )

        prediction = classifier(
            x
        )

        # Probability of Bleached Hard Coral
        bleaching_score = prediction[:, 0]

    # --------------------------------------------------------
    # Calculate gradients
    # --------------------------------------------------------

    gradients = tape.gradient(
        bleaching_score,
        conv_outputs
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if gradients is None:

        raise RuntimeError(
            "Gradients are None.\n"
            "The Grad-CAM target layer is not connected "
            "to the prediction graph."
        )

    # --------------------------------------------------------
    # Global average pooling of gradients
    # --------------------------------------------------------

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Remove batch dimension
    conv_outputs = conv_outputs[0]

    pooled_gradients = pooled_gradients[0]

    # --------------------------------------------------------
    # Weight feature maps by gradients
    # --------------------------------------------------------

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # --------------------------------------------------------
    # Keep only positive contributions
    # --------------------------------------------------------

    heatmap = tf.maximum(
        heatmap,
        0
    )

    # --------------------------------------------------------
    # Normalize heatmap
    # --------------------------------------------------------

    max_value = tf.reduce_max(
        heatmap
    )

    heatmap = heatmap / (
        max_value
        + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):

    image = tf.io.read_file(
        image_path
    )

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test dataset...")

test_paths, test_labels = load_split(
    "test"
)

print(
    "Test images:",
    len(test_paths)
)


# ============================================================
# LOAD SAVED STAGE 2 PREDICTIONS
# ============================================================

print("\nLoading saved Stage 2 predictions...")

test_probabilities = np.load(
    PROBABILITIES_PATH
)

saved_labels = np.load(
    LABELS_PATH
)

print(
    "Test probabilities:",
    len(test_probabilities)
)

print(
    "Saved labels:",
    len(saved_labels)
)


# ============================================================
# VERIFY DATA
# ============================================================

if len(test_paths) != len(test_probabilities):

    raise ValueError(
        "Number of test images does not match "
        "number of saved probabilities."
    )


if not np.array_equal(
    test_labels,
    saved_labels
):

    raise ValueError(
        "Test labels do not match saved Stage 2 labels."
    )


print(
    "Test data verification successful."
)


# ============================================================
# APPLY FIXED STAGE 2 THRESHOLD
# ============================================================

test_predictions = (
    test_probabilities >= THRESHOLD
).astype(int)


print(
    "\nDecision threshold:",
    THRESHOLD
)


# ============================================================
# IDENTIFY TN / FP / FN / TP
# ============================================================

categories = {

    "TN": [],

    "FP": [],

    "FN": [],

    "TP": []
}


for i in range(
    len(test_labels)
):

    true_label = int(
        test_labels[i]
    )

    prediction = int(
        test_predictions[i]
    )

    # --------------------------------------------------------
    # True Negative
    # Actual Healthy
    # Predicted Healthy
    # --------------------------------------------------------

    if (
        true_label == 0
        and prediction == 0
    ):

        categories["TN"].append(i)

    # --------------------------------------------------------
    # False Positive
    # Actual Healthy
    # Predicted Bleached
    # --------------------------------------------------------

    elif (
        true_label == 0
        and prediction == 1
    ):

        categories["FP"].append(i)

    # --------------------------------------------------------
    # False Negative
    # Actual Bleached
    # Predicted Healthy
    # --------------------------------------------------------

    elif (
        true_label == 1
        and prediction == 0
    ):

        categories["FN"].append(i)

    # --------------------------------------------------------
    # True Positive
    # Actual Bleached
    # Predicted Bleached
    # --------------------------------------------------------

    elif (
        true_label == 1
        and prediction == 1
    ):

        categories["TP"].append(i)


# ============================================================
# PRINT CONFUSION CATEGORY COUNTS
# ============================================================

print("\n" + "=" * 60)

print(
    "CONFUSION CATEGORY COUNTS"
)

print("=" * 60)

for category, indices in categories.items():

    print(
        f"{category}: {len(indices)}"
    )


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for category in categories:

    category_dir = os.path.join(
        OUTPUT_DIR,
        category
    )

    os.makedirs(
        category_dir,
        exist_ok=True
    )


# ============================================================
# CATEGORY DESCRIPTIONS
# ============================================================

category_descriptions = {

    "TN":
        "True Negative: Healthy coral correctly classified as Healthy",

    "FP":
        "False Positive: Healthy coral incorrectly classified as Bleached",

    "FN":
        "False Negative: Bleached coral incorrectly classified as Healthy",

    "TP":
        "True Positive: Bleached coral correctly classified as Bleached"
}


# ============================================================
# SELECT REPRESENTATIVE EXAMPLES
# ============================================================
#
# TN:
#   Select lowest bleaching probabilities.
#
# TP:
#   Select highest bleaching probabilities.
#
# FP/FN:
#   Select cases closest to the threshold.
#
# This gives us useful examples for qualitative analysis.
# ============================================================

selected_examples = {}


for category, indices in categories.items():

    if len(indices) == 0:

        selected_examples[category] = []

        continue

    # --------------------------------------------------------
    # True Positives
    # --------------------------------------------------------

    if category == "TP":

        sorted_indices = sorted(
            indices,
            key=lambda i:
                test_probabilities[i],
            reverse=True
        )

    # --------------------------------------------------------
    # True Negatives
    # --------------------------------------------------------

    elif category == "TN":

        sorted_indices = sorted(
            indices,
            key=lambda i:
                test_probabilities[i]
        )

    # --------------------------------------------------------
    # False Positives / False Negatives
    # --------------------------------------------------------

    else:

        sorted_indices = sorted(
            indices,
            key=lambda i:
                abs(
                    test_probabilities[i]
                    - THRESHOLD
                )
        )

    selected_examples[category] = (
        sorted_indices[:NUM_EXAMPLES]
    )


# ============================================================
# GENERATE GRAD-CAM VISUALIZATIONS
# ============================================================

analysis_records = []


for category, indices in selected_examples.items():

    print("\n" + "=" * 60)

    print(
        category,
        "-",
        category_descriptions[category]
    )

    print("=" * 60)

    if len(indices) == 0:

        print(
            "No examples found."
        )

        continue

    category_dir = os.path.join(
        OUTPUT_DIR,
        category
    )

    # --------------------------------------------------------
    # Process selected examples
    # --------------------------------------------------------

    for number, index in enumerate(
        indices,
        start=1
    ):

        image_path = test_paths[index]

        true_label = int(
            test_labels[index]
        )

        probability = float(
            test_probabilities[index]
        )

        predicted_label = int(
            test_predictions[index]
        )

        print(
            f"\nExample {number}"
        )

        print(
            "True class:",
            CLASS_NAMES[true_label]
        )

        print(
            "Bleaching probability:",
            f"{probability:.4f}"
        )

        print(
            "Predicted class:",
            CLASS_NAMES[predicted_label]
        )

        print(
            "Image:",
            image_path
        )

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        image = load_image(
            image_path
        )

        # ----------------------------------------------------
        # Generate Grad-CAM
        # ----------------------------------------------------

        heatmap = make_gradcam_heatmap(
            image
        )

        # ----------------------------------------------------
        # Convert original image
        # ----------------------------------------------------

        original_image = (
            image.numpy()
            .astype(np.uint8)
        )

        # ----------------------------------------------------
        # Resize heatmap
        # ----------------------------------------------------

        heatmap_resized = tf.image.resize(
            heatmap[..., np.newaxis],
            IMAGE_SIZE
        ).numpy().squeeze()

        # ----------------------------------------------------
        # Create figure
        # ----------------------------------------------------

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(12, 4)
        )

        # ====================================================
        # ORIGINAL IMAGE
        # ====================================================

        axes[0].imshow(
            original_image
        )

        axes[0].set_title(
            "Original Image"
        )

        axes[0].axis(
            "off"
        )

        # ====================================================
        # GRAD-CAM HEATMAP
        # ====================================================

        axes[1].imshow(
            heatmap_resized,
            cmap="jet"
        )

        axes[1].set_title(
            "Grad-CAM"
        )

        axes[1].axis(
            "off"
        )

        # ====================================================
        # GRAD-CAM OVERLAY
        # ====================================================

        axes[2].imshow(
            original_image
        )

        axes[2].imshow(
            heatmap_resized,
            cmap="jet",
            alpha=0.45
        )

        axes[2].set_title(
            "Grad-CAM Overlay"
        )

        axes[2].axis(
            "off"
        )

        # ====================================================
        # SAVE FIGURE
        # ====================================================

        plt.tight_layout()

        output_path = os.path.join(
            category_dir,
            f"{category}_{number}.png"
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print(
            "Saved:",
            output_path
        )

        # ----------------------------------------------------
        # Save metadata
        # ----------------------------------------------------

        analysis_records.append({

            "category":
                category,

            "index":
                int(index),

            "image_path":
                image_path,

            "true_class":
                CLASS_NAMES[true_label],

            "predicted_class":
                CLASS_NAMES[predicted_label],

            "bleaching_probability":
                probability,

            "threshold":
                THRESHOLD,

            "output_path":
                output_path
        })


# ============================================================
# SAVE METADATA
# ============================================================

metadata_path = os.path.join(
    OUTPUT_DIR,
    "analysis_metadata.json"
)


with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        analysis_records,
        f,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)

print(
    "STAGE 3.3 COMPLETE"
)

print("=" * 60)

print("\nGenerated examples:")

for category, indices in selected_examples.items():

    print(
        f"{category}: {len(indices)}"
    )

print(
    "\nOutput directory:",
    OUTPUT_DIR
)

print(
    "\nMetadata:",
    metadata_path
)

print("\n" + "=" * 60)
print("NEXT STEP: QUALITATIVE GRAD-CAM ANALYSIS")
print("=" * 60)

print(
    "\nAnalyze whether the highlighted regions "
    "correspond to coral structures, bleaching-like "
    "visual regions, or background/water."
)
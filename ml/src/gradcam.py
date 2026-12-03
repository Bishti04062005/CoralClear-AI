import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from data_pipeline import load_split


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_PATH = "ml/models/coral_efficientnetb0_stage2.keras"

OUTPUT_DIR = "ml/gradcam"

IMAGE_SIZE = (224, 224)

# Grad-CAM target layer
LAST_CONV_LAYER = "top_conv"

# Stage 2 locked threshold
THRESHOLD = 0.35


# =========================================================
# LOAD MODEL
# =========================================================

print("=" * 60)
print("STAGE 3 - GRAD-CAM EXPLAINABILITY")
print("=" * 60)

print("\nLoading Stage 2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Stage 2 model loaded successfully.")


# =========================================================
# GET EFFICIENTNETB0
# =========================================================

base_model = model.get_layer("efficientnetb0")

print("\nEfficientNetB0 found.")

print(f"Grad-CAM layer: {LAST_CONV_LAYER}")

target_layer = base_model.get_layer(LAST_CONV_LAYER)

print(
    f"Target layer output shape: "
    f"{target_layer.output.shape}"
)


# =========================================================
# CREATE GRAD-CAM MODEL
# =========================================================

grad_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=[
        target_layer.output,
        base_model.output
    ]
)


# =========================================================
# GRAD-CAM FUNCTION
# =========================================================

def make_gradcam_heatmap(image):

    image = tf.cast(image, tf.float32)

    if len(image.shape) == 3:
        image = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:

        conv_outputs, base_output = grad_model(
            image,
            training=False
        )

        # Stage 2 classifier after EfficientNet
        x = model.get_layer(
            "global_average_pooling"
        )(base_output)

        x = model.get_layer(
            "dropout"
        )(x, training=False)

        prediction = model.get_layer(
            "bleaching_probability"
        )(x)

        bleaching_score = prediction[:, 0]

    gradients = tape.gradient(
        bleaching_score,
        conv_outputs
    )

    # Average gradients across spatial dimensions
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    conv_outputs = conv_outputs[0]
    pooled_gradients = pooled_gradients[0]

    # Weight each feature map
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # ReLU
    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize
    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / max_value,
        heatmap
    )

    return heatmap.numpy(), float(bleaching_score.numpy()[0])


# =========================================================
# LOAD IMAGE FROM DATASET PATH
# =========================================================

def load_image(image_path):

    image_bytes = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image_bytes,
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


# =========================================================
# SAVE GRAD-CAM
# =========================================================

def save_gradcam(
    image,
    heatmap,
    probability,
    true_label,
    output_path
):

    image_uint8 = tf.cast(
        tf.clip_by_value(
            image,
            0,
            255
        ),
        tf.uint8
    ).numpy()

    plt.figure(
        figsize=(12, 4)
    )

    # -----------------------------------------------------
    # Original image
    # -----------------------------------------------------

    plt.subplot(1, 3, 1)

    plt.imshow(image_uint8)

    plt.title("Original Image")

    plt.axis("off")


    # -----------------------------------------------------
    # Heatmap
    # -----------------------------------------------------

    plt.subplot(1, 3, 2)

    plt.imshow(
        heatmap,
        cmap="jet"
    )

    plt.title("Grad-CAM")

    plt.axis("off")


    # -----------------------------------------------------
    # Overlay
    # -----------------------------------------------------

    plt.subplot(1, 3, 3)

    plt.imshow(image_uint8)

    plt.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )

    predicted_label = (
        1
        if probability >= THRESHOLD
        else 0
    )

    class_names = [
        "Healthy Hard Coral",
        "Bleached Hard Coral"
    ]

    plt.title(
        f"True: {class_names[true_label]}\n"
        f"Pred: {class_names[predicted_label]}\n"
        f"Bleaching Probability: {probability:.3f}"
    )

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# MAIN
# =========================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    healthy_dir = os.path.join(
        OUTPUT_DIR,
        "healthy"
    )

    bleached_dir = os.path.join(
        OUTPUT_DIR,
        "bleached"
    )

    os.makedirs(
        healthy_dir,
        exist_ok=True
    )

    os.makedirs(
        bleached_dir,
        exist_ok=True
    )


    # -----------------------------------------------------
    # Load test paths
    # -----------------------------------------------------

    print("\nLoading test image paths...")

    test_paths, test_labels = load_split(
        "test"
    )

    print(
        f"Test images: {len(test_paths)}"
    )


    # -----------------------------------------------------
    # Generate Grad-CAM for first examples
    # -----------------------------------------------------

    healthy_count = 0
    bleached_count = 0

    MAX_PER_CLASS = 5

    for image_path, true_label in zip(
        test_paths,
        test_labels
    ):

        if true_label == 0:

            if healthy_count >= MAX_PER_CLASS:
                continue

        else:

            if bleached_count >= MAX_PER_CLASS:
                continue


        print(
            f"\nProcessing: {image_path}"
        )

        image = load_image(
            image_path
        )

        heatmap, probability = make_gradcam_heatmap(
            image
        )

        predicted_label = (
            1
            if probability >= THRESHOLD
            else 0
        )


        class_names = [
            "Healthy Hard Coral",
            "Bleached Hard Coral"
        ]

        print(
            f"True class      : "
            f"{class_names[true_label]}"
        )

        print(
            f"Bleaching score : "
            f"{probability:.4f}"
        )

        print(
            f"Predicted class : "
            f"{class_names[predicted_label]}"
        )


        # -------------------------------------------------
        # Save result
        # -------------------------------------------------

        if true_label == 0:

            filename = (
                f"healthy_{healthy_count + 1}.png"
            )

            output_path = os.path.join(
                healthy_dir,
                filename
            )

            healthy_count += 1

        else:

            filename = (
                f"bleached_{bleached_count + 1}.png"
            )

            output_path = os.path.join(
                bleached_dir,
                filename
            )

            bleached_count += 1


        save_gradcam(
            image,
            heatmap,
            probability,
            true_label,
            output_path
        )


        print(
            f"Saved: {output_path}"
        )


        if (
            healthy_count >= MAX_PER_CLASS
            and
            bleached_count >= MAX_PER_CLASS
        ):
            break


    print("\n" + "=" * 60)

    print(
        "STAGE 3 INITIAL GRAD-CAM COMPLETE"
    )

    print("=" * 60)

    print(
        f"Healthy visualizations : "
        f"{healthy_count}"
    )

    print(
        f"Bleached visualizations : "
        f"{bleached_count}"
    )

    print(
        f"\nOutput directory: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
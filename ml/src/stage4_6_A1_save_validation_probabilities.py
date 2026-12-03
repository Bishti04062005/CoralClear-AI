import os
import numpy as np
import tensorflow as tf
from PIL import Image
from datasets import load_dataset, Image as HFImage

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_NAME = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

IMG_SIZE = 224
BATCH_SIZE = 32

MODEL_PATH = (
    "ml/models/"
    "coral_efficientnetb0_ablation_no_augmentation.keras"
)

PROB_PATH = (
    "ml/models/"
    "stage4_6_no_augmentation_val_probabilities.npy"
)

LABEL_PATH = (
    "ml/models/"
    "stage4_6_no_augmentation_val_labels.npy"
)

os.makedirs("ml/models", exist_ok=True)

print("=" * 70)
print("STAGE 4.6 - SAVE A1 VALIDATION PROBABILITIES")
print("=" * 70)

# ============================================================
# 1. CHECK THE SAVED A1 MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"A1 model not found: {MODEL_PATH}\n"
        "Check that the previous A1 training completed successfully."
    )

print("\nLoading the saved A1 model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("A1 model loaded successfully.")

# ============================================================
# 2. LOAD THE ORIGINAL DATASET
# ============================================================

print("\nLoading the NOAA coral dataset...")

dataset = load_dataset(DATASET_NAME)

dataset = dataset.cast_column(
    "image",
    HFImage(decode=False)
)

validation_data = dataset["validation"]

print("Validation samples:", len(validation_data))

# ============================================================
# 3. EXTRACT VALIDATION PATHS AND LABELS
#    0 = CORAL (healthy)
#    1 = CORAL_BL (bleached)
# ============================================================

image_paths = []
validation_labels = []

for i in range(len(validation_data)):
    example = validation_data[i]
    image_info = example["image"]

    if isinstance(image_info, dict):
        path = image_info.get("path")
    else:
        path = None

    if not path:
        raise ValueError(
            f"Could not extract image path at index {i}: "
            f"{image_info}"
        )

    normalized_path = str(path).replace("\\", "/")
    path_parts = [
        part.upper() for part in normalized_path.split("/")
    ]

    if "CORAL_BL" in path_parts:
        label = 1
    elif "CORAL" in path_parts:
        label = 0
    else:
        raise ValueError(
            f"Could not identify class from path: {path}"
        )

    image_paths.append(str(path))
    validation_labels.append(label)

image_paths = np.asarray(image_paths, dtype=str)
validation_labels = np.asarray(
    validation_labels,
    dtype=np.int32
)

print("\nValidation label counts:")
print("Healthy (0):", int(np.sum(validation_labels == 0)))
print("Bleached (1):", int(np.sum(validation_labels == 1)))

# ============================================================
# 4. LOAD IMAGES
#    Keep preprocessing consistent with the A1 training script.
# ============================================================

def load_image(path, label):
    path = path.numpy().decode("utf-8")

    with Image.open(path) as img:
        image = img.convert("RGB")
        image = image.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.BILINEAR
        )
        image = np.asarray(image, dtype=np.float32)

    # Same scaling used in the supplied A1 training script.
    image = image / 255.0

    return image, np.float32(label.numpy())


def tf_load_image(path, label):
    image, label = tf.py_function(
        func=load_image,
        inp=[path, label],
        Tout=[tf.float32, tf.float32]
    )

    image.set_shape([IMG_SIZE, IMG_SIZE, 3])
    label.set_shape([])

    return image, label


# Do NOT shuffle validation data.
validation_ds = tf.data.Dataset.from_tensor_slices(
    (image_paths, validation_labels)
)

validation_ds = validation_ds.map(
    tf_load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

validation_ds = validation_ds.batch(BATCH_SIZE)
validation_ds = validation_ds.prefetch(tf.data.AUTOTUNE)

# ============================================================
# 5. GENERATE VALIDATION PROBABILITIES
# ============================================================

print("\nGenerating validation probabilities...")

validation_probabilities = model.predict(
    validation_ds,
    verbose=1
).ravel()

# ============================================================
# 6. VERIFY OUTPUTS
# ============================================================

if len(validation_probabilities) != len(validation_labels):
    raise ValueError(
        "The number of probabilities does not match "
        "the number of validation labels."
    )

if not np.all(np.isfinite(validation_probabilities)):
    raise ValueError(
        "Invalid probabilities detected (NaN or infinity)."
    )

print("\nValidation probability summary:")
print("Count:", len(validation_probabilities))
print("Minimum:", float(validation_probabilities.min()))
print("Maximum:", float(validation_probabilities.max()))
print("Mean:", float(validation_probabilities.mean()))

# ============================================================
# 7. SAVE OUTPUTS FOR A1 THRESHOLD ANALYSIS
# ============================================================

np.save(PROB_PATH, validation_probabilities)
np.save(LABEL_PATH, validation_labels)

print("\nSaved successfully:")
print(PROB_PATH)
print(LABEL_PATH)

print("\n" + "=" * 70)
print("A1 VALIDATION PROBABILITIES SAVED")
print("No training was performed.")
print("A2 has NOT been started.")
print("=" * 70)

"""
Stage 4.6 — A1 Ablation Study
EfficientNetB0 fine-tuning WITHOUT data augmentation.

Protocol:
1. Load the trained Stage 1 model.
2. Reuse its trained EfficientNetB0 backbone and classification head.
3. Remove the augmentation layer from the model graph.
4. Fine-tune using the same settings as Stage 2.
5. Select A1's decision threshold using validation data only.
6. Evaluate once on the held-out test set.
7. Save predictions, metrics, threshold analysis, and comparison.

Classes:
    0 = CORAL    (Healthy hard coral)
    1 = CORAL_BL (Bleached hard coral)
"""

import os
import json
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from datasets import load_dataset, Image as HFImage

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

DATASET_NAME = (
    "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"
)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-5
DROPOUT_RATE = 0.30

CLASS_WEIGHT = {
    0: 0.8029,
    1: 1.3250,
}

MODEL_DIR = "ml/models"

STAGE1_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "coral_efficientnetb0_stage1.keras",
)

ABLATION_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "coral_efficientnetb0_ablation_no_augmentation.keras",
)

VAL_PROB_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_no_augmentation_val_probabilities.npy",
)

VAL_LABEL_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_no_augmentation_val_labels.npy",
)

VAL_THRESHOLD_CSV = os.path.join(
    MODEL_DIR,
    "stage4_6_A1_validation_threshold_analysis.csv",
)

BEST_THRESHOLD_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_A1_best_threshold.json",
)

TEST_PROB_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_no_augmentation_test_probabilities.npy",
)

TEST_PRED_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_no_augmentation_test_predictions.npy",
)

TEST_LABEL_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_no_augmentation_test_labels.npy",
)

METRICS_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_no_augmentation_metrics.json",
)

COMPARISON_PATH = os.path.join(
    MODEL_DIR,
    "stage4_6_ablation_comparison_final.csv",
)

os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 72)
print("STAGE 4.6 — A1 ABLATION WITHOUT DATA AUGMENTATION")
print("=" * 72)

# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

if not os.path.exists(STAGE1_MODEL_PATH):
    raise FileNotFoundError(
        f"\nStage 1 model not found:\n{STAGE1_MODEL_PATH}\n"
        "Check that the trained Stage 1 model exists before continuing."
    )

if os.path.exists(ABLATION_MODEL_PATH):
    print(
        "\nWARNING: An older A1 checkpoint exists and will be "
        "overwritten when the new best checkpoint is saved."
    )
    print("Back up the old checkpoint first if you need to retain it.")

# ============================================================
# 4. LOAD DATASET AND RETAIN IMAGE PATHS
# ============================================================

print("\nLoading NOAA coral dataset...")

dataset = load_dataset(DATASET_NAME)

dataset = dataset.cast_column(
    "image",
    HFImage(decode=False),
)

print(dataset)

# ============================================================
# 5. EXTRACT IMAGE PATHS AND LABELS
# ============================================================

def extract_image_path(example):
    image_value = example.get("image")

    if isinstance(image_value, dict):
        path = image_value.get("path")

        if path:
            return str(path)

    raise ValueError(
        f"Could not extract image path. "
        f"Example keys: {list(example.keys())}"
    )


def label_from_path(path):
    normalized = str(path).replace("\\", "/").upper()
    parts = normalized.split("/")

    if "CORAL_BL" in parts:
        return 1

    if "CORAL" in parts:
        return 0

    raise ValueError(
        f"Could not identify CORAL/CORAL_BL class in path: {path}"
    )


def prepare_split(split, split_name):
    paths = []
    labels = []

    for index in range(len(split)):
        example = split[index]
        path = extract_image_path(example)
        label = label_from_path(path)

        paths.append(path)
        labels.append(label)

    paths = np.asarray(paths, dtype=str)
    labels = np.asarray(labels, dtype=np.int32)

    print(f"\n{split_name}: {len(paths)} images")
    print(f"  Healthy (0): {int(np.sum(labels == 0))}")
    print(f"  Bleached (1): {int(np.sum(labels == 1))}")

    if len(paths) != len(labels):
        raise ValueError(f"Path/label mismatch in {split_name}.")

    return paths, labels


train_paths, train_labels = prepare_split(
    dataset["train"], "Train"
)

val_paths, val_labels = prepare_split(
    dataset["validation"], "Validation"
)

test_paths, test_labels = prepare_split(
    dataset["test"], "Test"
)

expected_sizes = {
    "train": 7292,
    "validation": 1562,
    "test": 1565,
}

actual_sizes = {
    "train": len(train_paths),
    "validation": len(val_paths),
    "test": len(test_paths),
}

print("\nChecking expected split sizes...")

for split_name, expected in expected_sizes.items():
    actual = actual_sizes[split_name]
    print(f"{split_name}: {actual} (expected {expected})")

    if actual != expected:
        raise ValueError(
            f"Unexpected {split_name} size: {actual}; "
            f"expected {expected}. Stop and inspect the dataset."
        )

# ============================================================
# 6. IMAGE LOADER
# ============================================================

def load_image(path, label):
    path = path.numpy().decode("utf-8")

    with Image.open(path) as img:
        image = img.convert("RGB")
        image = image.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.BILINEAR,
        )
        image = np.asarray(image, dtype=np.float32)

    # IMPORTANT:
    # Keep pixel values in the 0–255 range.
    # Keras EfficientNetB0 contains its own rescaling layer.
    # Do NOT divide by 255.0 here.

    return image, np.float32(label.numpy())


def tf_load_image(path, label):
    image, label = tf.py_function(
        func=load_image,
        inp=[path, label],
        Tout=[tf.float32, tf.float32],
    )

    image.set_shape([IMG_SIZE, IMG_SIZE, 3])
    label.set_shape([])

    return image, label


def create_tf_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(
        tf_load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = create_tf_dataset(
    train_paths,
    train_labels,
    training=True,
)

val_ds = create_tf_dataset(
    val_paths,
    val_labels,
    training=False,
)

test_ds = create_tf_dataset(
    test_paths,
    test_labels,
    training=False,
)

# Verify pixel range.
sample_images, sample_labels = next(iter(train_ds))

print("\nImage pipeline verification:")
print("Batch shape:", sample_images.shape)
print("Pixel minimum:", float(tf.reduce_min(sample_images)))
print("Pixel maximum:", float(tf.reduce_max(sample_images)))

if float(tf.reduce_max(sample_images)) > 255.0:
    raise ValueError("Unexpected pixel range.")

# ============================================================
# 7. LOAD TRAINED STAGE 1 MODEL
# ============================================================

print("\nLoading trained Stage 1 model...")

stage1_model = tf.keras.models.load_model(
    STAGE1_MODEL_PATH,
    compile=False,
)

print("\nStage 1 top-level layers:")
for layer in stage1_model.layers:
    print(f"  {layer.name}: {layer.__class__.__name__}")

required_layers = [
    "efficientnetb0",
    "global_average_pooling",
    "dropout",
    "bleaching_probability",
]

missing_layers = [
    name
    for name in required_layers
    if not any(layer.name == name for layer in stage1_model.layers)
]

if missing_layers:
    raise ValueError(
        "\nThe saved Stage 1 model does not contain the expected "
        f"layers: {missing_layers}\n"
        "Do not guess layer names. Inspect the printed layer list "
        "and update the script accordingly."
    )

base_model = stage1_model.get_layer("efficientnetb0")
gap_layer = stage1_model.get_layer("global_average_pooling")
dropout_layer = stage1_model.get_layer("dropout")
classifier_layer = stage1_model.get_layer("bleaching_probability")

# ============================================================
# 8. STAGE 2-STYLE FINE-TUNING
# ============================================================

base_model.trainable = True

# Freeze the first 100 EfficientNetB0 layers.
for layer in base_model.layers[:100]:
    layer.trainable = False

# Freeze all BatchNormalization layers.
for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization,
    ):
        layer.trainable = False

# Build a new model that bypasses the augmentation layer.
# Reuse the Stage 1 backbone and classification-head weights.
inputs = tf.keras.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3),
    name="input_image",
)

x = base_model(inputs, training=False)
x = gap_layer(x)
x = dropout_layer(x)
outputs = classifier_layer(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="EfficientNetB0_A1_NoAugmentation",
)

print("\nA1 model created from Stage 1 weights.")
print("The augmentation layer is excluded from the new model graph.")

# ============================================================
# 9. COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
    ),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ],
)

model.summary()

# ============================================================
# 10. CALLBACKS
# ============================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=ABLATION_MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1,
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1,
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=1,
    min_lr=1e-7,
    verbose=1,
)

# ============================================================
# 11. TRAIN A1 WITHOUT AUGMENTATION
# ============================================================

print("\n" + "=" * 72)
print("STARTING A1 TRAINING")
print("Augmentation: DISABLED")
print("=" * 72)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=CLASS_WEIGHT,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
    ],
    verbose=1,
)

# ============================================================
# 12. LOAD BEST CHECKPOINT
# ============================================================

print("\nLoading best A1 checkpoint...")

model = tf.keras.models.load_model(
    ABLATION_MODEL_PATH,
    compile=False,
)

# ============================================================
# 13. VALIDATION PROBABILITIES
# ============================================================

print("\nGenerating A1 validation probabilities...")

val_probabilities = model.predict(
    val_ds,
    verbose=1,
).ravel()

if len(val_probabilities) != len(val_labels):
    raise ValueError("Validation probability/label count mismatch.")

if not np.all(np.isfinite(val_probabilities)):
    raise ValueError("Invalid validation probabilities detected.")

np.save(VAL_PROB_PATH, val_probabilities)
np.save(VAL_LABEL_PATH, val_labels)

print("\nValidation probability summary:")
print("Count:", len(val_probabilities))
print("Minimum:", float(val_probabilities.min()))
print("Maximum:", float(val_probabilities.max()))
print("Mean:", float(val_probabilities.mean()))
print("Saved:", VAL_PROB_PATH)
print("Saved:", VAL_LABEL_PATH)

# ============================================================
# 14. SELECT THRESHOLD USING VALIDATION DATA ONLY
# ============================================================

print("\nSelecting A1 threshold using validation F1...")

threshold_rows = []

for threshold in np.round(
    np.arange(0.01, 1.00, 0.01),
    2,
):
    val_predictions = (
        val_probabilities >= threshold
    ).astype(np.int32)

    threshold_rows.append({
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(val_labels, val_predictions)
        ),
        "precision": float(
            precision_score(
                val_labels,
                val_predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                val_labels,
                val_predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                val_labels,
                val_predictions,
                zero_division=0,
            )
        ),
    })

threshold_df = pd.DataFrame(threshold_rows)

threshold_df.to_csv(
    VAL_THRESHOLD_CSV,
    index=False,
)

# Select maximum validation F1.
# Tie-break: higher validation accuracy, then threshold closest to 0.5.
best_f1 = threshold_df["f1"].max()

best_candidates = threshold_df[
    np.isclose(threshold_df["f1"], best_f1)
].copy()

best_candidates["distance_from_0_5"] = (
    best_candidates["threshold"] - 0.5
).abs()

best_candidates = best_candidates.sort_values(
    by=["accuracy", "distance_from_0_5"],
    ascending=[False, True],
)

best_row = best_candidates.iloc[0]
best_threshold = float(best_row["threshold"])

threshold_info = {
    "selection_method": "Maximum validation F1",
    "tie_break": (
        "Higher validation accuracy, then threshold closest to 0.5"
    ),
    "best_threshold": best_threshold,
    "validation_accuracy": float(best_row["accuracy"]),
    "validation_precision": float(best_row["precision"]),
    "validation_recall": float(best_row["recall"]),
    "validation_f1": float(best_row["f1"]),
    "validation_samples": int(len(val_labels)),
}

with open(BEST_THRESHOLD_PATH, "w", encoding="utf-8") as f:
    json.dump(threshold_info, f, indent=4)

print("\nBest validation threshold:", best_threshold)
print("Validation accuracy:", f"{best_row['accuracy']:.4f}")
print("Validation precision:", f"{best_row['precision']:.4f}")
print("Validation recall:", f"{best_row['recall']:.4f}")
print("Validation F1:", f"{best_row['f1']:.4f}")
print("Threshold analysis saved:", VAL_THRESHOLD_CSV)
print("Selected threshold saved:", BEST_THRESHOLD_PATH)

# ============================================================
# 15. TEST EVALUATION — RUN ONCE WITH LOCKED THRESHOLD
# ============================================================

print("\n" + "=" * 72)
print("FINAL A1 TEST EVALUATION")
print("Threshold selected from validation data")
print("=" * 72)

test_probabilities = model.predict(
    test_ds,
    verbose=1,
).ravel()

if len(test_probabilities) != len(test_labels):
    raise ValueError("Test probability/label count mismatch.")

if not np.all(np.isfinite(test_probabilities)):
    raise ValueError("Invalid test probabilities detected.")

test_predictions = (
    test_probabilities >= best_threshold
).astype(np.int32)

accuracy = accuracy_score(test_labels, test_predictions)

precision = precision_score(
    test_labels,
    test_predictions,
    zero_division=0,
)

recall = recall_score(
    test_labels,
    test_predictions,
    zero_division=0,
)

f1 = f1_score(
    test_labels,
    test_predictions,
    zero_division=0,
)

roc_auc = roc_auc_score(
    test_labels,
    test_probabilities,
)

cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=[0, 1],
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    float(tn / (tn + fp))
    if (tn + fp) > 0
    else 0.0
)

print("\nA1 TEST RESULTS")
print("-" * 50)
print(f"Threshold  : {best_threshold:.2f}")
print(f"Accuracy   : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision  : {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall     : {recall:.4f} ({recall * 100:.2f}%)")
print(f"F1 Score   : {f1:.4f} ({f1 * 100:.2f}%)")
print(f"ROC-AUC    : {roc_auc:.4f} ({roc_auc * 100:.2f}%)")
print(f"Specificity: {specificity:.4f}")

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(
    classification_report(
        test_labels,
        test_predictions,
        labels=[0, 1],
        target_names=["Healthy", "Bleached"],
        digits=4,
        zero_division=0,
    )
)

# ============================================================
# 16. SAVE TEST PREDICTIONS
# ============================================================

np.save(TEST_PROB_PATH, test_probabilities)
np.save(TEST_PRED_PATH, test_predictions)
np.save(TEST_LABEL_PATH, test_labels)

metrics = {
    "experiment": (
        "EfficientNetB0 fine-tuning without data augmentation"
    ),
    "dataset": DATASET_NAME,
    "seed": SEED,
    "initialization": "Trained Stage 1 model",
    "augmentation": False,
    "input_pixel_range": "0-255",
    "image_size": IMG_SIZE,
    "batch_size": BATCH_SIZE,
    "epochs_requested": EPOCHS,
    "epochs_completed": len(history.history["loss"]),
    "learning_rate_initial": LEARNING_RATE,
    "dropout": DROPOUT_RATE,
    "class_weights": CLASS_WEIGHT,
    "threshold_selection": "Validation maximum F1",
    "threshold": best_threshold,
    "validation_metrics_at_selected_threshold": {
        "accuracy": float(best_row["accuracy"]),
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1": float(best_row["f1"]),
    },
    "test_metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "specificity": float(specificity),
    },
    "confusion_matrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    },
    "train_samples": int(len(train_labels)),
    "validation_samples": int(len(val_labels)),
    "test_samples": int(len(test_labels)),
}

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

# ============================================================
# 17. COMPARE A1 AGAINST STAGE 2
# ============================================================

# Official Stage 2 test results from the completed experiment.
stage2_metrics = {
    "Model": "Stage 2 EfficientNetB0 + Augmentation",
    "Augmentation": "Yes",
    "Threshold": 0.35,
    "Accuracy": 0.8875,
    "Precision": 0.8257,
    "Recall": 0.8900,
    "F1": 0.8567,
    "ROC_AUC": 0.9512,
}

a1_metrics = {
    "Model": "Stage 4.6 A1 EfficientNetB0 - No Augmentation",
    "Augmentation": "No",
    "Threshold": best_threshold,
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Recall": float(recall),
    "F1": float(f1),
    "ROC_AUC": float(roc_auc),
}

comparison = pd.DataFrame([
    stage2_metrics,
    a1_metrics,
])

difference_row = {
    "Model": "Difference (A1 - Stage 2)",
    "Augmentation": "-",
    "Threshold": "-",
    "Accuracy": float(accuracy - stage2_metrics["Accuracy"]),
    "Precision": float(precision - stage2_metrics["Precision"]),
    "Recall": float(recall - stage2_metrics["Recall"]),
    "F1": float(f1 - stage2_metrics["F1"]),
    "ROC_AUC": float(roc_auc - stage2_metrics["ROC_AUC"]),
}

comparison = pd.concat(
    [comparison, pd.DataFrame([difference_row])],
    ignore_index=True,
)

comparison.to_csv(
    COMPARISON_PATH,
    index=False,
)

# ============================================================
# 18. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 72)
print("FILES SAVED")
print("=" * 72)

for path in [
    ABLATION_MODEL_PATH,
    VAL_PROB_PATH,
    VAL_LABEL_PATH,
    VAL_THRESHOLD_CSV,
    BEST_THRESHOLD_PATH,
    TEST_PROB_PATH,
    TEST_PRED_PATH,
    TEST_LABEL_PATH,
    METRICS_PATH,
    COMPARISON_PATH,
]:
    print(path)

print("\nSTAGE 2 vs A1")
print(comparison.to_string(index=False))

print("\n" + "=" * 72)
print("STAGE 4.6 A1 COMPLETED")
print("A2 has NOT been started.")
print("=" * 72)


"""
A2 Experiment: Frozen EfficientNetB0 + No Data Augmentation

Run from the Coral_Reef_AI project root:
    python ml/src/stage4_6_ablation_frozen_no_augmentation.py

Required checkpoint:
    ml/models/coral_efficientnetb0_stage1.keras

Input preprocessing:
    RGB, 224x224, pixel values 0-255.
    No division by 255 and no data augmentation.

Threshold:
    Selected using validation data only.
    Test data is evaluated once at the selected threshold.
"""

import io
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from datasets import ClassLabel, load_dataset
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
DATASET_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
MAX_EPOCHS = 10
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.30

# Established NOAA training class weights
CLASS_WEIGHTS = {0: 0.8029, 1: 1.3250}

# Expected label meaning
HEALTHY_LABEL = 0
BLEACHED_LABEL = 1

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "ml" / "models"
CACHE_DIR = ROOT / "ml" / "data_cache" / "noaa_a2"

STAGE1_PATH = MODEL_DIR / "coral_efficientnetb0_stage1.keras"
A2_MODEL_PATH = (
    MODEL_DIR / "coral_efficientnetb0_A2_frozen_no_augmentation.keras"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. DATASET HELPERS
# ============================================================

def get_image_column(split):
    """Identify the image column."""
    for name, feature in split.features.items():
        if feature.__class__.__name__ == "Image":
            return name

    for name in split.column_names:
        if name.lower() in {"image", "img", "picture"}:
            return name

    raise ValueError(
        f"Cannot find image column. Columns: {split.column_names}"
    )


def get_label_from_image_path(image_value):
    """
    Recover the class label from the original Hugging Face image path.
    CORAL = 0 (healthy)
    CORAL_BL = 1 (bleached)
    """
    filename = getattr(image_value, "filename", None)

    if not filename and isinstance(image_value, dict):
        filename = image_value.get("path")

    if not filename:
        raise ValueError(
            "Cannot recover the original image path. "
            "Expected image.filename or image['path']."
        )

    path_parts = [part.upper() for part in Path(filename).parts]

    if "CORAL" in path_parts:
        return 0

    if "CORAL_BL" in path_parts:
        return 1

    raise ValueError(
        f"Could not identify CORAL/CORAL_BL class folder in: {filename}"
    )



def normalize_name(value):
    """Normalize class names such as CORAL_BL."""
    value = str(value).replace("\\", "/").strip()
    value = value.split("/")[-1]
    value = Path(value).stem
    return value.upper()


def create_label_mapper(split, label_column):
    """
    Map CORAL to 0 and CORAL_BL to 1.

    For Hugging Face ClassLabel features, use the declared class names
    to determine the index mapping instead of assuming index order.
    """
    feature = split.features[label_column]
    class_names = getattr(feature, "names", None)

    if class_names:
        print(f"Class names declared by dataset: {class_names}")

        mapping = {}
        for index, class_name in enumerate(class_names):
            name = normalize_name(class_name)

            if name == "CORAL":
                mapping[index] = 0
            elif name == "CORAL_BL":
                mapping[index] = 1

        if len(mapping) == 2:
            print(f"Verified label mapping: {mapping}")

            def map_label(value):
                index = int(value)
                if index not in mapping:
                    raise ValueError(f"Unknown class index: {index}")
                return mapping[index]

            return map_label

    def map_label(value):
        if isinstance(value, (int, np.integer)):
            index = int(value)
            if index in (0, 1):
                return index
            raise ValueError(f"Unexpected numeric label: {value}")

        name = normalize_name(value)

        if name == "CORAL":
            return 0
        if name == "CORAL_BL":
            return 1

        raise ValueError(
            f"Unknown label {value!r}. Expected CORAL or CORAL_BL."
        )

    return map_label


def save_image(image_value, output_path):
    """
    Support the image formats Hugging Face may return:
    - PIL image, including PngImageFile
    - Dictionary containing bytes or path
    - Local image path
    """
    if isinstance(image_value, Image.Image):
        image = image_value.convert("RGB")
        image = image.resize(IMAGE_SIZE)
        image.save(output_path, format="JPEG", quality=95)
        return

    if isinstance(image_value, dict):
        image_bytes = image_value.get("bytes")
        image_path = image_value.get("path")

        if image_bytes:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.convert("RGB").resize(IMAGE_SIZE).save(
                    output_path, format="JPEG", quality=95
                )
            return

        if image_path:
            with Image.open(image_path) as image:
                image.convert("RGB").resize(IMAGE_SIZE).save(
                    output_path, format="JPEG", quality=95
                )
            return

        raise ValueError("Image dictionary has no usable bytes or path.")

    if isinstance(image_value, (str, Path)):
        with Image.open(image_value) as image:
            image.convert("RGB").resize(IMAGE_SIZE).save(
                output_path, format="JPEG", quality=95
            )
        return

    raise ValueError(
        f"Unsupported image format: {type(image_value)}"
    )



def prepare_split(split, split_name):
    """Cache resized images and recover labels from their original paths."""
    image_column = get_image_column(split)

    print(f"\n{split_name}: {len(split)} images")
    print(f"Image column: {image_column}")

    split_cache = CACHE_DIR / split_name
    split_cache.mkdir(parents=True, exist_ok=True)

    paths = []
    labels = []

    for index, example in enumerate(split):
        image_value = example[image_column]
        label = get_label_from_image_path(image_value)

        output_path = split_cache / f"{split_name}_{index:06d}.jpg"

        if not output_path.exists():
            try:
                save_image(image_value, output_path)
            except Exception as error:
                raise ValueError(
                    f"Could not process {split_name} image {index}: {error}"
                ) from error

        paths.append(str(output_path))
        labels.append(label)

        if (index + 1) % 1000 == 0:
            print(f"Processed {index + 1}/{len(split)} images")

    labels = np.asarray(labels, dtype=np.int32)

    unique, counts = np.unique(labels, return_counts=True)
    distribution = dict(zip(unique.tolist(), counts.tolist()))

    print("Label distribution (0=healthy, 1=bleached):", distribution)

    if set(unique.tolist()) != {0, 1}:
        raise ValueError(
            f"Expected both classes in {split_name}; found {distribution}"
        )

    return np.asarray(paths), labels


def resolve_splits(dataset):
    """Find train, validation, and test splits."""
    print("Available splits:", list(dataset.keys()))

    train_key = "train" if "train" in dataset else None
    val_key = next(
        (key for key in ("validation", "valid", "val") if key in dataset),
        None,
    )
    test_key = "test" if "test" in dataset else None

    if not all((train_key, val_key, test_key)):
        raise ValueError(
            "Expected train, validation/val, and test splits. "
            f"Found: {list(dataset.keys())}"
        )

    return train_key, val_key, test_key


# ============================================================
# 3. TENSORFLOW INPUT PIPELINE
# ============================================================

def make_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            min(len(paths), 10000),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def load_one(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image_bytes, channels=3)
        image = tf.image.resize(
            image, IMAGE_SIZE, antialias=True
        )

        # Keep the established EfficientNet input range: 0-255.
        # Do not divide by 255.
        image = tf.cast(image, tf.float32)
        label = tf.cast(label, tf.float32)

        return image, label

    dataset = dataset.map(
        load_one,
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ============================================================
# 4. BUILD A2 MODEL
# ============================================================

def build_model():
    if not STAGE1_PATH.exists():
        raise FileNotFoundError(
            f"Stage 1 model not found:\n{STAGE1_PATH}\n"
            "Check that coral_efficientnetb0_stage1.keras exists."
        )

    print("Loading Stage 1 checkpoint:", STAGE1_PATH)

    stage1 = tf.keras.models.load_model(
        STAGE1_PATH,
        compile=False,
    )

    try:
        backbone = stage1.get_layer("efficientnetb0")
    except ValueError as error:
        raise ValueError(
            "The Stage 1 model has no top-level layer named "
            "'efficientnetb0'. Check the model's layer names."
        ) from error

    # A2: freeze the entire backbone.
    backbone.trainable = False

    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        name="image",
    )

    # No augmentation layer is used.
    features = backbone(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(features)

    x = tf.keras.layers.Dropout(
        DROPOUT_RATE,
        name="dropout",
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="bleaching_probability",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="A2_frozen_no_augmentation",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy", threshold=0.5
            ),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(
                name="precision", thresholds=0.5
            ),
            tf.keras.metrics.Recall(
                name="recall", thresholds=0.5
            ),
        ],
    )

    print("Backbone trainable:", backbone.trainable)
    print("Total parameters:", f"{model.count_params():,}")
    print(
        "Trainable parameters:",
        f"{sum(int(np.prod(v.shape)) for v in model.trainable_weights):,}",
    )

    return model


# ============================================================
# 5. METRICS AND THRESHOLD SELECTION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_validation_threshold(y_val, val_probabilities):
    """Maximize validation F1. The test set is not used here."""
    rows = []

    for threshold in np.round(np.arange(0.01, 1.00, 0.01), 2):
        rows.append(
            calculate_metrics(
                y_val,
                val_probabilities,
                float(threshold),
            )
        )

    table = pd.DataFrame(rows)
    table["distance_from_050"] = (
        table["threshold"] - 0.50
    ).abs()

    table = table.sort_values(
        ["f1", "accuracy", "distance_from_050"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    table.drop(columns=["distance_from_050"]).to_csv(
        MODEL_DIR / "stage4_6_A2_validation_threshold_analysis.csv",
        index=False,
    )

    best = table.iloc[0]
    result = {
        "threshold": float(best["threshold"]),
        "validation_f1": float(best["f1"]),
        "validation_accuracy": float(best["accuracy"]),
        "validation_precision": float(best["precision"]),
        "validation_recall": float(best["recall"]),
    }

    with open(
        MODEL_DIR / "stage4_6_A2_best_threshold.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=2)

    return result["threshold"], table.drop(
        columns=["distance_from_050"]
    )


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():
    print("=" * 65)
    print("A2: FROZEN BACKBONE + NO AUGMENTATION")
    print("=" * 65)
    print("Project root:", ROOT)
    print("TensorFlow version:", tf.__version__)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Augmentation: DISABLED")
    print("Backbone: FROZEN")
    print("Pixel range: 0-255")

    # [1/8] Load data
    print("\n[1/8] Loading NOAA dataset...")
    dataset = load_dataset(DATASET_ID)

    train_key, val_key, test_key = resolve_splits(dataset)

    # [2/8] Prepare paths and labels
    print("\n[2/8] Preparing image paths and labels...")
    train_paths, y_train = prepare_split(
        dataset[train_key], "train"
    )
    val_paths, y_val = prepare_split(
        dataset[val_key], "validation"
    )
    test_paths, y_test = prepare_split(
        dataset[test_key], "test"
    )

    # [3/8] TensorFlow pipelines
    print("\n[3/8] Creating TensorFlow datasets...")
    train_ds = make_dataset(train_paths, y_train, training=True)
    val_ds = make_dataset(val_paths, y_val, training=False)
    test_ds = make_dataset(test_paths, y_test, training=False)

    # [4/8] Model
    print("\n[4/8] Building A2 model...")
    model = build_model()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(A2_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # [5/8] Training
    print(f"\n[5/8] Training for at most {MAX_EPOCHS} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        class_weight=CLASS_WEIGHTS,
        callbacks=callbacks,
        verbose=1,
    )

    pd.DataFrame(history.history).to_csv(
        MODEL_DIR / "stage4_6_A2_training_history.csv",
        index=False,
    )

    # Load the best checkpoint saved by ModelCheckpoint.
    if A2_MODEL_PATH.exists():
        print("\nLoading best A2 checkpoint...")
        model = tf.keras.models.load_model(
            A2_MODEL_PATH,
            compile=False,
        )

    # [6/8] Validation probabilities
    print("\n[6/8] Predicting validation probabilities...")
    val_probabilities = model.predict(val_ds, verbose=1).ravel()

    np.save(
        MODEL_DIR / "stage4_6_A2_val_probabilities.npy",
        val_probabilities,
    )
    np.save(
        MODEL_DIR / "stage4_6_A2_val_labels.npy",
        y_val,
    )

    # [7/8] Choose threshold using validation data only
    print("\n[7/8] Selecting threshold using validation data...")
    threshold, threshold_table = choose_validation_threshold(
        y_val,
        val_probabilities,
    )

    print(f"Selected validation threshold: {threshold:.2f}")
    print("\nTop validation thresholds:")
    print(threshold_table.head(5).to_string(index=False))

    # [8/8] Test evaluation
    print("\n[8/8] Evaluating test set...")
    test_probabilities = model.predict(test_ds, verbose=1).ravel()
    test_predictions = (
        test_probabilities >= threshold
    ).astype(np.int32)

    np.save(
        MODEL_DIR / "stage4_6_A2_test_probabilities.npy",
        test_probabilities,
    )
    np.save(
        MODEL_DIR / "stage4_6_A2_test_predictions.npy",
        test_predictions,
    )
    np.save(
        MODEL_DIR / "stage4_6_A2_test_labels.npy",
        y_test,
    )

    metrics = calculate_metrics(
        y_test,
        test_probabilities,
        threshold,
    )

    metrics.update({
        "experiment": "A2_frozen_backbone_no_augmentation",
        "dataset": DATASET_ID,
        "epochs_completed": len(history.history["loss"]),
        "max_epochs": MAX_EPOCHS,
        "backbone_frozen": True,
        "augmentation_enabled": False,
    })

    with open(
        MODEL_DIR / "stage4_6_A2_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    # Reference results from earlier runs.
    # These are comparison references, not recalculated in this script.
    comparison = pd.DataFrame([
        {
            "experiment": "Stage2_fine_tuned_with_augmentation",
            "threshold": 0.35,
            "accuracy": 0.8875,
            "precision": 0.8257,
            "recall": 0.8900,
            "f1": 0.8567,
            "roc_auc": 0.9512,
        },
        {
            "experiment": "A1_partial_fine_tuning_no_augmentation",
            "threshold": 0.58,
            "accuracy": 0.8946,
            "precision": 0.8711,
            "recall": 0.8460,
            "f1": 0.8584,
            "roc_auc": 0.9486,
        },
        {
            "experiment": "A2_frozen_backbone_no_augmentation",
            "threshold": metrics["threshold"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
        },
    ])

    comparison.to_csv(
        MODEL_DIR / "stage4_6_A2_comparison_final.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("A2 TEST RESULTS")
    print("=" * 65)

    for key in [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "specificity",
        "tn",
        "fp",
        "fn",
        "tp",
    ]:
        print(f"{key:>12}: {metrics[key]}")

    print("\nOutputs saved in:")
    print(MODEL_DIR)
    print("\nA2 complete. A3 has NOT been started.")


if __name__ == "__main__":
    main()

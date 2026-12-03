
import csv
import json
from pathlib import Path

import tensorflow as tf

from build_model import build_model


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path("ml/experiments/E2_LAB")
MANIFEST_PATH = EXPERIMENT_DIR / "manifest.csv"

MODEL_DIR = Path("ml/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    MODEL_DIR / "coral_efficientnetb0_E2_LAB.keras"
)

HISTORY_PATH = EXPERIMENT_DIR / "training_history.csv"
METADATA_PATH = EXPERIMENT_DIR / "training_metadata.json"

BATCH_SIZE = 32
EPOCHS = 10
IMAGE_SIZE = (224, 224)


# ============================================================
# LOAD MANIFEST
# ============================================================

def load_manifest(split_name):

    image_paths = []
    labels = []

    with open(
        MANIFEST_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "split",
            "label",
            "output_path"
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "E2 manifest is missing required columns."
            )

        for row in reader:

            if row["split"] == split_name:

                image_paths.append(row["output_path"])
                labels.append(int(row["label"]))

    if not image_paths:
        raise ValueError(
            f"No images found for split: {split_name}"
        )

    return image_paths, labels


# ============================================================
# LOAD E2 LAB IMAGE
# ============================================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_png(
        image,
        channels=3
    )

    image = tf.ensure_shape(
        image,
        [224, 224, 3]
    )

    # Preserve 0-255 pixel range.
    # Consistent with the existing EfficientNetB0 pipeline.
    image = tf.cast(
        image,
        tf.float32
    )

    return image, tf.cast(label, tf.float32)


# ============================================================
# CREATE TF.DATA DATASET
# ============================================================

def create_dataset(paths, labels, shuffle=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if shuffle:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E2 LAB MODEL TRAINING")
    print("=" * 60)

    # Load training and validation only.
    # Test set is deliberately not loaded.

    train_paths, train_labels = load_manifest("train")

    val_paths, val_labels = load_manifest("validation")

    print("\nDataset sizes:")
    print("Training:", len(train_paths))
    print("Validation:", len(val_paths))

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    total = len(train_labels)

    healthy_count = train_labels.count(0)
    bleached_count = train_labels.count(1)

    class_weight = {
        0: total / (2 * healthy_count),
        1: total / (2 * bleached_count)
    }

    print("\nClass weights:")
    print(f"Healthy: {class_weight[0]:.4f}")
    print(f"Bleached: {class_weight[1]:.4f}")

    # --------------------------------------------------------
    # TF.DATA PIPELINES
    # --------------------------------------------------------

    train_dataset = create_dataset(
        train_paths,
        train_labels,
        shuffle=True
    )

    val_dataset = create_dataset(
        val_paths,
        val_labels,
        shuffle=False
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    print("\nBuilding EfficientNetB0...")

    model = build_model()

    # --------------------------------------------------------
    # COMPILE
    # --------------------------------------------------------

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),

        loss=tf.keras.losses.BinaryCrossentropy(),

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="recall"
            ),

            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    # --------------------------------------------------------
    # CALLBACKS
    # --------------------------------------------------------

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nStarting E2 training...")

    history = model.fit(

        train_dataset,

        validation_data=val_dataset,

        epochs=EPOCHS,

        class_weight=class_weight,

        callbacks=[
            early_stopping,
            checkpoint
        ]
    )

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history_keys = list(history.history.keys())

    with open(
        HISTORY_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["epoch"] + history_keys
        )

        for index in range(len(history.history["loss"])):

            writer.writerow(
                [index + 1] + [
                    history.history[key][index]
                    for key in history_keys
                ]
            )

    # --------------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------------

    best_epoch = (
        min(
            range(len(history.history["val_loss"])),
            key=lambda i: history.history["val_loss"][i]
        ) + 1
    )

    metadata = {
        "experiment": "E2_LAB",
        "architecture": "EfficientNetB0",
        "pretrained_weights": "ImageNet",
        "preprocessing": "Partial LAB chromaticity correction",
        "correction_strength": 0.15,
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "maximum_epochs": EPOCHS,
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "loss": "BinaryCrossentropy",
        "class_weights": {
            "0": class_weight[0],
            "1": class_weight[1]
        },
        "augmentation": [
            "RandomFlip(horizontal)",
            "RandomRotation(0.05)",
            "RandomZoom(0.10)",
            "RandomContrast(0.10)"
        ],
        "best_epoch": best_epoch,
        "best_validation_loss": float(
            history.history["val_loss"][best_epoch - 1]
        ),
        "model_path": str(MODEL_PATH),
        "history_path": str(HISTORY_PATH)
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("E2 TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)

    print(
        "Best validation loss:",
        f"{metadata['best_validation_loss']:.4f}"
    )

    print("Model saved:", MODEL_PATH)
    print("History saved:", HISTORY_PATH)
    print("Metadata saved:", METADATA_PATH)


if __name__ == "__main__":
    main()

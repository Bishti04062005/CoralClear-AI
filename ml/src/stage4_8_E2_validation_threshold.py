
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path("ml/experiments/E2_LAB")

MODEL_PATH = Path(
    "ml/models/coral_efficientnetb0_E2_LAB.keras"
)

MANIFEST_PATH = EXPERIMENT_DIR / "manifest.csv"

BATCH_SIZE = 32

PROBABILITIES_PATH = EXPERIMENT_DIR / "val_probabilities.npy"
LABELS_PATH = EXPERIMENT_DIR / "val_labels.npy"

THRESHOLD_CSV = (
    EXPERIMENT_DIR / "validation_threshold_analysis.csv"
)

THRESHOLD_JSON = (
    EXPERIMENT_DIR / "best_validation_threshold.json"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

def load_validation_data():

    paths = []
    labels = []

    with open(
        MANIFEST_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["split"] == "validation":

                paths.append(row["output_path"])
                labels.append(int(row["label"]))

    if len(paths) != 1562:
        raise ValueError(
            f"Expected 1562 validation images, found {len(paths)}"
        )

    return paths, np.asarray(labels, dtype=np.int32)


# ============================================================
# IMAGE PIPELINE
# ============================================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_png(
        image,
        channels=3
    )

    image = tf.ensure_shape(
        image,
        [224, 224, 3]
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


def create_dataset(paths, labels):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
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
# MAIN THRESHOLD ANALYSIS
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E2 VALIDATION THRESHOLD ANALYSIS")
    print("=" * 60)

    paths, labels = load_validation_data()

    print("\nValidation images:", len(paths))
    print("Healthy:", int(np.sum(labels == 0)))
    print("Bleached:", int(np.sum(labels == 1)))

    print("\nLoading E2 model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    dataset = create_dataset(
        paths,
        labels
    )

    print("\nGenerating validation probabilities...")

    probabilities = model.predict(
        dataset,
        verbose=1
    ).reshape(-1)

    if len(probabilities) != len(labels):
        raise ValueError(
            "Probability count does not match label count."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "Non-finite probabilities detected."
        )

    # Save validation predictions
    np.save(
        PROBABILITIES_PATH,
        probabilities
    )

    np.save(
        LABELS_PATH,
        labels
    )

    auc = roc_auc_score(
        labels,
        probabilities
    )

    print(f"\nValidation ROC-AUC: {auc:.4f}")

    # --------------------------------------------------------
    # THRESHOLD ANALYSIS
    # --------------------------------------------------------

    results = []

    for threshold in np.arange(0.01, 1.00, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1]
        ).ravel()

        accuracy = accuracy_score(
            labels,
            predictions
        )

        precision = precision_score(
            labels,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            labels,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) else 0
        )

        results.append({
            "threshold": round(float(threshold), 2),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "roc_auc": float(auc)
        })

    # --------------------------------------------------------
    # SELECT BEST THRESHOLD
    # --------------------------------------------------------

    best = sorted(
        results,
        key=lambda row: (
            row["f1"],
            row["accuracy"],
            -abs(row["threshold"] - 0.50)
        ),
        reverse=True
    )[0]

    # Save threshold analysis
    with open(
        THRESHOLD_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # Save selected threshold
    with open(
        THRESHOLD_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("E2 BEST VALIDATION THRESHOLD")
    print("=" * 60)

    for key, value in best.items():
        print(f"{key}: {value}")

    print("\nSaved:")
    print(PROBABILITIES_PATH)
    print(LABELS_PATH)
    print(THRESHOLD_CSV)
    print(THRESHOLD_JSON)

    print("\nThreshold selection used validation data only.")
    print("Test data was not loaded or evaluated.")


if __name__ == "__main__":
    main()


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
    confusion_matrix,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path("ml/experiments/E1_CLAHE")

MODEL_PATH = Path(
    "ml/models/coral_efficientnetb0_E1_CLAHE.keras"
)

MANIFEST_PATH = EXPERIMENT_DIR / "manifest.csv"

THRESHOLD_PATH = (
    EXPERIMENT_DIR / "best_validation_threshold.json"
)

BATCH_SIZE = 32

RESULTS_JSON = EXPERIMENT_DIR / "test_metrics.json"
RESULTS_CSV = EXPERIMENT_DIR / "test_predictions.csv"

PROBABILITIES_PATH = EXPERIMENT_DIR / "test_probabilities.npy"
PREDICTIONS_PATH = EXPERIMENT_DIR / "test_predictions.npy"
LABELS_PATH = EXPERIMENT_DIR / "test_labels.npy"


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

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

            if row["split"] == "test":

                paths.append(row["enhanced_path"])
                labels.append(int(row["label"]))

    if len(paths) != 1565:
        raise ValueError(
            f"Expected 1565 test images, found {len(paths)}"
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
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E1 TEST EVALUATION")
    print("=" * 60)

    # Load threshold selected on validation data
    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        threshold_data = json.load(file)

    threshold = float(threshold_data["threshold"])

    print(f"\nValidation-selected threshold: {threshold:.2f}")

    # Load test data
    paths, labels = load_test_data()

    print("\nTest images:", len(paths))
    print("Healthy:", int(np.sum(labels == 0)))
    print("Bleached:", int(np.sum(labels == 1)))

    # Load model
    print("\nLoading E1 model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    # Generate probabilities
    print("\nGenerating test probabilities...")

    dataset = create_dataset(paths, labels)

    probabilities = model.predict(
        dataset,
        verbose=1
    ).reshape(-1)

    if len(probabilities) != len(labels):
        raise ValueError("Probability and label counts differ.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Non-finite probabilities detected.")

    # Apply fixed validation threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)

    precision = precision_score(
        labels, predictions, zero_division=0
    )

    recall = recall_score(
        labels, predictions, zero_division=0
    )

    f1 = f1_score(
        labels, predictions, zero_division=0
    )

    auc = roc_auc_score(labels, probabilities)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    # Save arrays
    np.save(PROBABILITIES_PATH, probabilities)
    np.save(PREDICTIONS_PATH, predictions)
    np.save(LABELS_PATH, labels)

    # Save detailed predictions
    with open(
        RESULTS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "actual_label",
            "predicted_probability",
            "predicted_label",
            "correct"
        ])

        for path, actual, probability, predicted in zip(
            paths,
            labels,
            probabilities,
            predictions
        ):

            writer.writerow([
                path,
                int(actual),
                float(probability),
                int(predicted),
                bool(actual == predicted)
            ])

    # Prepare results
    metrics = {
        "experiment": "E1_CLAHE",
        "threshold": threshold,
        "threshold_source": "validation",
        "test_samples": len(labels),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "specificity": float(specificity),
        "roc_auc": float(auc),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
    }

    with open(
        RESULTS_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    # Display results
    print("\n" + "=" * 60)
    print("E1 FINAL TEST RESULTS")
    print("=" * 60)

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "roc_auc"
    ]:
        print(f"{key}: {metrics[key]:.4f}")

    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    print("\nClassification Report:")

    print(
        classification_report(
            labels,
            predictions,
            target_names=[
                "Healthy Hard Coral",
                "Bleached Hard Coral"
            ],
            zero_division=0
        )
    )

    print("\nSaved:")
    print(RESULTS_JSON)
    print(RESULTS_CSV)
    print(PROBABILITIES_PATH)
    print(PREDICTIONS_PATH)
    print(LABELS_PATH)

    print("\nE1 test evaluation completed.")


if __name__ == "__main__":
    main()


import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.getcwd()

EXPERIMENT_DIR = os.path.join(
    PROJECT_ROOT,
    "ml",
    "experiments",
    "E3_DCP"
)

MANIFEST_PATH = os.path.join(
    EXPERIMENT_DIR,
    "manifest.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "ml",
    "models",
    "coral_efficientnetb0_E3_DCP.keras"
)

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)

THRESHOLDS = np.arange(
    0.01,
    1.00,
    0.01
)


# ============================================================
# 1. LOAD VALIDATION MANIFEST
# ============================================================

def load_validation_manifest():

    df = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "split",
        "label",
        "output_path"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "E3 manifest is missing required columns."
        )

    val_df = df[
        df["split"] == "validation"
    ].copy()

    if len(val_df) != 1562:
        raise ValueError(
            f"Expected 1562 validation images, found {len(val_df)}"
        )

    paths = val_df["output_path"].tolist()

    labels = val_df["label"].astype(int).to_numpy()

    if not all(os.path.exists(path) for path in paths):
        raise FileNotFoundError(
            "One or more E3 validation images are missing."
        )

    return paths, labels


# ============================================================
# 2. LOAD IMAGE
# ============================================================

def load_image(image_path):

    image = tf.io.read_file(image_path)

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

    return image


# ============================================================
# 3. CREATE VALIDATION DATASET
# ============================================================

def create_validation_dataset(paths):

    dataset = tf.data.Dataset.from_tensor_slices(
        paths
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# 4. CALCULATE METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ============================================================
# 5. MAIN VALIDATION ANALYSIS
# ============================================================

def main():

    print("=" * 60)
    print("CORALCLEAR AI - E3 VALIDATION THRESHOLD ANALYSIS")
    print("=" * 60)

    # --------------------------------------------------------
    # LOAD VALIDATION DATA
    # --------------------------------------------------------

    paths, y_val = load_validation_manifest()

    print("\nValidation images:", len(paths))
    print("Healthy:", int(np.sum(y_val == 0)))
    print("Bleached:", int(np.sum(y_val == 1)))

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print("\nLoading E3 DCP model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("E3 model loaded successfully.")

    # --------------------------------------------------------
    # GENERATE PROBABILITIES
    # --------------------------------------------------------

    val_dataset = create_validation_dataset(
        paths
    )

    print("\nGenerating validation probabilities...")

    probabilities = model.predict(
        val_dataset,
        verbose=1
    ).reshape(-1)

    if len(probabilities) != len(y_val):
        raise ValueError(
            "Prediction count does not match validation labels."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "Non-finite prediction probabilities detected."
        )

    # --------------------------------------------------------
    # SAVE VALIDATION PROBABILITIES
    # --------------------------------------------------------

    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "val_probabilities.npy"
        ),
        probabilities
    )

    np.save(
        os.path.join(
            EXPERIMENT_DIR,
            "val_labels.npy"
        ),
        y_val
    )

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    auc = roc_auc_score(
        y_val,
        probabilities
    )

    print(f"\nValidation ROC-AUC: {auc:.4f}")

    # --------------------------------------------------------
    # THRESHOLD ANALYSIS
    # --------------------------------------------------------

    results = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold
        )

        metrics["roc_auc"] = float(auc)

        results.append(metrics)

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # SELECT BEST THRESHOLD
    # --------------------------------------------------------

    best_f1 = results_df["f1"].max()

    candidates = results_df[
        np.isclose(
            results_df["f1"],
            best_f1
        )
    ].copy()

    candidates["distance_from_050"] = abs(
        candidates["threshold"] - 0.50
    )

    best_row = candidates.sort_values(
        by=[
            "accuracy",
            "distance_from_050"
        ],
        ascending=[
            False,
            True
        ]
    ).iloc[0]

    best_threshold = float(
        best_row["threshold"]
    )

    # --------------------------------------------------------
    # DISPLAY BEST RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("E3 BEST VALIDATION THRESHOLD")
    print("=" * 60)

    for key, value in best_row.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # --------------------------------------------------------
    # SAVE THRESHOLD ANALYSIS
    # --------------------------------------------------------

    csv_path = os.path.join(
        EXPERIMENT_DIR,
        "validation_threshold_analysis.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE SELECTED THRESHOLD
    # --------------------------------------------------------

    threshold_metadata = {
        "experiment": "E3_DCP",
        "selected_threshold": best_threshold,
        "selection_method": (
            "Maximum validation F1-score; "
            "tie-break by highest accuracy; "
            "then closest to 0.50"
        ),
        "validation_metrics": {
            "accuracy": float(best_row["accuracy"]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1": float(best_row["f1"]),
            "specificity": float(best_row["specificity"]),
            "roc_auc": float(auc)
        },
        "confusion_matrix": {
            "tn": int(best_row["tn"]),
            "fp": int(best_row["fp"]),
            "fn": int(best_row["fn"]),
            "tp": int(best_row["tp"])
        },
        "validation_images": len(y_val),
        "test_data_used": False
    }

    json_path = os.path.join(
        EXPERIMENT_DIR,
        "best_validation_threshold.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_metadata,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\nSaved:")
    print("ml/experiments/E3_DCP/val_probabilities.npy")
    print("ml/experiments/E3_DCP/val_labels.npy")
    print("ml/experiments/E3_DCP/validation_threshold_analysis.csv")
    print("ml/experiments/E3_DCP/best_validation_threshold.json")

    print("\nThreshold selection used validation data only.")
    print("Test data was not loaded or evaluated.")

    print("\nE3 validation analysis completed.")


if __name__ == "__main__":
    main()

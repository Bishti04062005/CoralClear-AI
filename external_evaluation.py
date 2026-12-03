
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# PROJECT PATHS AND EXISTING INFERENCE PIPELINE
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from ml.app.inference import MODEL_CONFIG, PREPROCESSORS, load_model

MANIFEST_PATH = (
    ROOT / "ml/external_validation/metadata/"
    "external_validation_manifest.csv"
)

OUTPUT_DIR = ROOT / "ml/external_validation/results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32

# --------------------------------------------------
# LOAD AND VALIDATE MANIFEST
# --------------------------------------------------

print("Loading external validation manifest...")

df = pd.read_csv(MANIFEST_PATH)

required_columns = {
    "filepath", "true_label", "filename_source"
}

if not required_columns.issubset(df.columns):
    raise ValueError("Manifest is missing required columns.")

label_mapping = {
    "healthy": 0,
    "bleached": 1
}

df["true_label"] = df["true_label"].str.lower()

if not set(df["true_label"]).issubset(label_mapping):
    raise ValueError("Unexpected ground-truth label.")

y_true = df["true_label"].map(label_mapping).to_numpy()

if len(df) != 1169:
    raise ValueError(f"Expected 1169 images, found {len(df)}")

print("Images:", len(df))
print("Healthy:", int((y_true == 0).sum()))
print("Bleached:", int((y_true == 1).sum()))

# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(y, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp) if (tn + fp) > 0 else 0.0
    )

    return {
        "threshold": threshold,
        "samples": len(y),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall_sensitivity": recall_score(
            y, predictions, zero_division=0
        ),
        "specificity": specificity,
        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y, probabilities)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# --------------------------------------------------
# EVALUATE EACH MODEL
# --------------------------------------------------

all_predictions = []
overall_metrics = []
source_metrics = []

for model_name, config in MODEL_CONFIG.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    model = load_model(model_name)

    preprocess = PREPROCESSORS[config["preprocessing"]]
    threshold = config["threshold"]

    model_probabilities = []

    # Process images in batches.
    for start in range(0, len(df), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(df))
        batch_images = []

        for _, row in df.iloc[start:end].iterrows():

            image_path = ROOT / row["filepath"]

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            image_bytes = image_path.read_bytes()

            processed = preprocess(image_bytes)

            if processed.shape != (224, 224, 3):
                raise ValueError(
                    f"Unexpected preprocessing shape: "
                    f"{processed.shape} for {image_path.name}"
                )

            batch_images.append(processed)

        batch_array = np.stack(batch_images).astype(
            np.float32
        )

        batch_probabilities = model.predict(
            batch_array,
            batch_size=BATCH_SIZE,
            verbose=0
        ).reshape(-1)

        if not np.all(np.isfinite(batch_probabilities)):
            raise ValueError(
                f"Invalid probabilities from {model_name}"
            )

        if np.any(
            (batch_probabilities < 0) |
            (batch_probabilities > 1)
        ):
            raise ValueError(
                f"Probabilities outside [0,1] from {model_name}"
            )

        model_probabilities.extend(
            batch_probabilities.tolist()
        )

        print(
            f"Processed {end}/{len(df)} images"
        )

    probabilities = np.asarray(
        model_probabilities,
        dtype=np.float64
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Per-image results
    for i, row in df.iterrows():

        all_predictions.append({
            "model": model_name,
            "filename": row["filepath"],
            "true_label": row["true_label"],
            "source": row["filename_source"],
            "bleaching_probability": probabilities[i],
            "healthy_probability": 1.0 - probabilities[i],
            "threshold": threshold,
            "predicted_label": (
                "bleached" if predictions[i] == 1
                else "healthy"
            ),
            "correct": bool(predictions[i] == y_true[i])
        })

    # Overall metrics
    overall = calculate_metrics(
        y_true, probabilities, threshold
    )

    overall["model"] = model_name
    overall_metrics.append(overall)

    print("\nOVERALL RESULTS")
    for key, value in overall.items():
        print(f"{key}: {value}")

    # BU and HBD subgroup metrics
    for source in sorted(df["filename_source"].unique()):

        mask = (
            df["filename_source"].to_numpy() == source
        )

        source_result = calculate_metrics(
            y_true[mask],
            probabilities[mask],
            threshold
        )

        source_result["model"] = model_name
        source_result["source"] = source

        source_metrics.append(source_result)

    del model

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

predictions_df = pd.DataFrame(all_predictions)
overall_df = pd.DataFrame(overall_metrics)
source_df = pd.DataFrame(source_metrics)

predictions_df.to_csv(
    OUTPUT_DIR / "external_per_image_predictions.csv",
    index=False
)

overall_df.to_csv(
    OUTPUT_DIR / "external_overall_metrics.csv",
    index=False
)

source_df.to_csv(
    OUTPUT_DIR / "external_source_metrics.csv",
    index=False
)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("SEVEN-MODEL EXTERNAL EVALUATION COMPLETED")
print("=" * 65)

display_columns = [
    "model",
    "accuracy",
    "precision",
    "recall_sensitivity",
    "specificity",
    "f1_score",
    "roc_auc"
]

print(
    overall_df[display_columns]
    .to_string(index=False)
)

print("\nRESULT FILES:")

for filename in [
    "external_per_image_predictions.csv",
    "external_overall_metrics.csv",
    "external_source_metrics.csv"
]:
    print(OUTPUT_DIR / filename)

print("\nAll original thresholds were preserved.")
print("No model training or threshold tuning was performed.")

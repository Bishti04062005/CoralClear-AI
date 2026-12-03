
from pathlib import Path
import pandas as pd
import json

ROOT = Path("ml")
OUTPUT = ROOT / "experiments" / "Stage4_13_Research_Reporting"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Recorded test-set metrics.
# Values are stored as proportions, not percentages.

results = [
    {
        "model": "Stage 1",
        "experiment_type": "Baseline",
        "method": "Frozen EfficientNetB0",
        "threshold": 0.45,
        "accuracy": 0.8543,
        "precision": 0.8010,
        "recall": 0.8173,
        "f1": 0.8090,
        "roc_auc": 0.9179,
    },
    {
        "model": "Stage 2",
        "experiment_type": "Baseline",
        "method": "Partially fine-tuned EfficientNetB0",
        "threshold": 0.35,
        "accuracy": 0.887540,
        "precision": 0.825746,
        "recall": 0.890017,
        "f1": 0.856678,
        "roc_auc": 0.951162,
    },
    {
        "model": "A1",
        "experiment_type": "Training ablation",
        "method": "Fine-tuning without augmentation",
        "threshold": 0.58,
        "accuracy": 0.894569,
        "precision": 0.871080,
        "recall": 0.846024,
        "f1": 0.858369,
        "roc_auc": 0.948563,
    },
    {
        "model": "A2",
        "experiment_type": "Training ablation",
        "method": "Frozen backbone without augmentation",
        "threshold": 0.51,
        "accuracy": 0.861981,
        "precision": 0.807882,
        "recall": 0.832487,
        "f1": 0.820000,
        "roc_auc": 0.920849,
    },
    {
        "model": "E1",
        "experiment_type": "Image enhancement",
        "method": "CLAHE",
        "threshold": 0.47,
        "accuracy": 0.84281150,
        "precision": 0.776000,
        "recall": 0.820643,
        "f1": 0.797697,
        "roc_auc": 0.910288,
    },
    {
        "model": "E2",
        "experiment_type": "Image enhancement",
        "method": "LAB colour correction",
        "threshold": 0.45,
        "accuracy": 0.85239617,
        "precision": 0.775229,
        "recall": 0.857868,
        "f1": 0.814458,
        "roc_auc": 0.917521,
    },
    {
        "model": "E3",
        "experiment_type": "Image enhancement",
        "method": "Dark Channel Prior",
        "threshold": 0.39,
        "accuracy": 0.84281150,
        "precision": 0.763359,
        "recall": 0.846024,
        "f1": 0.802568,
        "roc_auc": 0.912422,
    },
]

df = pd.DataFrame(results)

# Convert metrics to percentage values for reporting.
metric_columns = [
    "accuracy", "precision", "recall", "f1", "roc_auc"
]

for column in metric_columns:
    df[column] = df[column] * 100

df = df.rename(columns={
    "accuracy": "accuracy_percent",
    "precision": "precision_percent",
    "recall": "recall_percent",
    "f1": "f1_percent",
    "roc_auc": "roc_auc_percent",
})

csv_path = OUTPUT / "consolidated_test_results.csv"
df.to_csv(csv_path, index=False, float_format="%.4f")

# Save a JSON copy for reproducibility.
json_path = OUTPUT / "consolidated_test_results.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\n========== STAGE 4.13.1 COMPLETE ==========")
print("\nConsolidated experimental results:\n")
print(df.to_string(index=False))

print("\nSaved files:")
print(csv_path)
print(json_path)
print("\nTotal configurations:", len(df))
print("Metrics per configuration:", len(metric_columns))


from pathlib import Path
import numpy as np

root = Path("ml/models")

models = {
    "Stage 2": {
        "probabilities": "stage2_test_probabilities.npy",
        "predictions": "stage2_test_predictions.npy",
        "threshold": 0.35,
    },
    "A1": {
        "probabilities": "stage4_6_no_augmentation_test_probabilities.npy",
        "predictions": "stage4_6_no_augmentation_test_predictions.npy",
        "threshold": 0.58,
    },
    "A2": {
        "probabilities": "stage4_6_A2_test_probabilities.npy",
        "predictions": "stage4_6_A2_test_predictions.npy",
        "threshold": 0.51,
    },
}

print("\n========== PREDICTION CONSISTENCY CHECK ==========")

for name, config in models.items():
    probabilities = np.load(root / config["probabilities"])
    saved_predictions = np.load(root / config["predictions"])

    reconstructed = (probabilities >= config["threshold"]).astype(int)

    print(f"\n{name}")
    print("Threshold:", config["threshold"])
    print("Probability count:", len(probabilities))
    print("Prediction count:", len(saved_predictions))
    print("Saved predictions match reconstructed:",
          np.array_equal(saved_predictions, reconstructed))
    print("Prediction disagreements:",
          int(np.sum(saved_predictions != reconstructed)))

print("\n========== CHECK COMPLETE ==========")

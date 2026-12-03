import numpy as np

path = "ml/models/threshold_analysis.npy"

results = np.load(path, allow_pickle=True).tolist()

print("\nSTAGE 1 VALIDATION THRESHOLD RESULTS")
print("-" * 55)

for item in results:
    print(
        f"Threshold: {item['threshold']:.2f} | "
        f"F1: {item['f1']:.4f} | "
        f"Accuracy: {item['accuracy']:.4f}"
    )

best = max(results, key=lambda x: x["f1"])

print("\nBEST VALIDATION THRESHOLD")
print("-" * 55)
print("Threshold:", best["threshold"])
print("Validation F1:", best["f1"])
print("Validation Accuracy:", best["accuracy"])
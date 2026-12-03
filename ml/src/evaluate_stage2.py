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

from data_pipeline import load_split, create_tf_dataset


MODEL_PATH = "ml/models/coral_efficientnetb0_stage2.keras"
THRESHOLD = 0.35


print("=" * 60)
print("STAGE 2 - FINAL TEST EVALUATION")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load TEST dataset
# ---------------------------------------------------------

print("\nLoading test dataset...")

test_paths, test_labels = load_split("test")

test_dataset = create_tf_dataset(
    test_paths,
    test_labels,
    shuffle=False
)

true_labels = np.array(test_labels)

print(f"Test samples: {len(true_labels)}")


# ---------------------------------------------------------
# 2. Load Stage 2 model
# ---------------------------------------------------------

print("\nLoading Stage 2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Stage 2 model loaded successfully.")


# ---------------------------------------------------------
# 3. Generate probabilities
# ---------------------------------------------------------

print("\nGenerating test probabilities...")

probabilities = model.predict(
    test_dataset,
    verbose=1
).ravel()


# ---------------------------------------------------------
# 4. Apply LOCKED validation threshold
# ---------------------------------------------------------

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# ---------------------------------------------------------
# 5. Calculate metrics
# ---------------------------------------------------------

accuracy = accuracy_score(
    true_labels,
    predictions
)

precision = precision_score(
    true_labels,
    predictions,
    zero_division=0
)

recall = recall_score(
    true_labels,
    predictions,
    zero_division=0
)

f1 = f1_score(
    true_labels,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    true_labels,
    probabilities
)

cm = confusion_matrix(
    true_labels,
    predictions
)


# ---------------------------------------------------------
# 6. Print results
# ---------------------------------------------------------

print("\n")
print("=" * 60)
print("STAGE 2 FINAL TEST RESULTS")
print("=" * 60)

print(f"Threshold : {THRESHOLD:.2f}")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


# ---------------------------------------------------------
# 7. Confusion matrix
# ---------------------------------------------------------

print("\nCONFUSION MATRIX")
print("-" * 40)

print("                Predicted")
print("                Healthy  Bleached")

print(
    f"Actual Healthy      "
    f"{cm[0,0]:4d}       "
    f"{cm[0,1]:4d}"
)

print(
    f"Actual Bleached     "
    f"{cm[1,0]:4d}       "
    f"{cm[1,1]:4d}"
)


# ---------------------------------------------------------
# 8. Classification report
# ---------------------------------------------------------

print("\nCLASSIFICATION REPORT")
print("-" * 60)

print(
    classification_report(
        true_labels,
        predictions,
        target_names=[
            "Healthy Hard Coral",
            "Bleached Hard Coral"
        ],
        digits=4
    )
)


# ---------------------------------------------------------
# 9. Save results
# ---------------------------------------------------------

np.save(
    "ml/models/stage2_test_probabilities.npy",
    probabilities
)

np.save(
    "ml/models/stage2_test_predictions.npy",
    predictions
)

np.save(
    "ml/models/stage2_test_labels.npy",
    true_labels
)

print("\nResults saved:")
print("ml/models/stage2_test_probabilities.npy")
print("ml/models/stage2_test_predictions.npy")
print("ml/models/stage2_test_labels.npy")

print("\n" + "=" * 60)
print("STAGE 2 TEST EVALUATION COMPLETE")
print("=" * 60)
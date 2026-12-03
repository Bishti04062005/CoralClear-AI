import os
from collections import Counter
from datasets import load_dataset, Image


print("=" * 80)
print("STAGE 4.5.2 — INDEPENDENT DATASET AUDIT")
print("=" * 80)

DATASET_NAME = "kuwaak/coral-health-classification"


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nLoading external dataset...")

dataset = load_dataset(DATASET_NAME)

print("Dataset loaded successfully.")


# ============================================================
# 2. DATASET INFORMATION
# ============================================================

print("\n")
print("=" * 80)
print("DATASET INFORMATION")
print("=" * 80)

for split_name in dataset.keys():
    print(f"{split_name:12s}: {len(dataset[split_name])} images")


# ============================================================
# 3. CAST IMAGE COLUMN
# ============================================================

print("\nCasting image column with decode=False...")

for split_name in dataset.keys():

    dataset[split_name] = dataset[split_name].cast_column(
        "image",
        Image(decode=False)
    )

print("Image paths available.")


# ============================================================
# 4. EXTRACT FILENAMES
# ============================================================

all_filenames = []

for split_name in dataset.keys():

    for example in dataset[split_name]:

        image_info = example["image"]

        path = image_info.get("path", "")

        filename = os.path.basename(path)

        all_filenames.append(filename)


# ============================================================
# 5. LABEL ANALYSIS
# ============================================================

print("\n")
print("=" * 80)
print("LABEL ANALYSIS")
print("=" * 80)

label_counter = Counter()

for filename in all_filenames:

    filename_lower = filename.lower()

    if "healthy" in filename_lower:
        label_counter["healthy"] += 1

    elif "unhealthy" in filename_lower:
        label_counter["bleached/unhealthy"] += 1

    elif "bleached" in filename_lower:
        label_counter["bleached"] += 1

    elif "dead" in filename_lower:
        label_counter["dead"] += 1

    else:
        label_counter["unknown"] += 1


for label, count in label_counter.items():
    print(f"{label:20s}: {count}")


# ============================================================
# 6. SAMPLE FILENAMES
# ============================================================

print("\n")
print("=" * 80)
print("SAMPLE FILENAMES")
print("=" * 80)

for filename in all_filenames[:30]:
    print(filename)


# ============================================================
# 7. DATASET SOURCES
# ============================================================

print("\n")
print("=" * 80)
print("SOURCE IDENTIFIERS IN FILENAMES")
print("=" * 80)

source_counter = Counter()

for filename in all_filenames:

    filename_lower = filename.lower()

    if "_bu_" in filename_lower:
        source_counter["BU"] += 1

    elif "_bhd_" in filename_lower:
        source_counter["BHD"] += 1

    elif "_eilat_" in filename_lower:
        source_counter["EILAT"] += 1

    else:
        source_counter["unknown"] += 1


for source, count in source_counter.items():
    print(f"{source:10s}: {count}")


# ============================================================
# 8. EXTERNAL EVALUATION ELIGIBILITY
# ============================================================

print("\n")
print("=" * 80)
print("EXTERNAL EVALUATION ELIGIBILITY")
print("=" * 80)

healthy_count = label_counter.get("healthy", 0)

bleached_count = (
    label_counter.get("bleached/unhealthy", 0)
    + label_counter.get("bleached", 0)
)

dead_count = label_counter.get("dead", 0)

print(f"\nHealthy candidates : {healthy_count}")
print(f"Bleached candidates: {bleached_count}")
print(f"Dead images       : {dead_count}")

print("""
For binary coral bleaching evaluation:

Healthy  -> label 0
Bleached -> label 1
Dead     -> EXCLUDED

The external dataset will NOT be used for training.
The Stage 2 model and its threshold of 0.35 remain unchanged.
""")


print("\n")
print("=" * 80)
print("STAGE 4.5.2.1 AUDIT COMPLETE")
print("=" * 80)
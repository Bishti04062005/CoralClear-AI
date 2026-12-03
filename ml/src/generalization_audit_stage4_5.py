import os
import re
from collections import Counter

from datasets import load_dataset, Image


print("=" * 80)
print("STAGE 4.5.1 — DATASET DIVERSITY AUDIT")
print("=" * 80)

DATASET_NAME = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nLoading dataset...")

dataset = load_dataset(DATASET_NAME)

print("\nDataset loaded successfully.")


# ============================================================
# 2. DISABLE IMAGE DECODING
# ============================================================

print("\nCasting image column with decode=False...")

for split_name in dataset.keys():
    dataset[split_name] = dataset[split_name].cast_column(
        "image",
        Image(decode=False)
    )

print("Image paths are now being accessed without decoding.")


# ============================================================
# 3. DATASET SPLITS
# ============================================================

print("\n")
print("=" * 80)
print("DATASET SPLITS")
print("=" * 80)

for split_name in dataset.keys():
    print(f"{split_name:12s}: {len(dataset[split_name])} images")


# ============================================================
# 4. EXTRACT IMAGE PATHS
# ============================================================

print("\n")
print("=" * 80)
print("EXTRACTING IMAGE PATH INFORMATION")
print("=" * 80)

split_information = {}

for split_name in dataset.keys():

    paths = []

    for example in dataset[split_name]:

        image_object = example["image"]

        path = image_object.get("path", None)

        if path is not None:
            paths.append(path)
        else:
            paths.append("UNKNOWN")

    split_information[split_name] = paths

    unknown_count = paths.count("UNKNOWN")

    print(
        f"{split_name:12s}: "
        f"{len(paths)} paths | "
        f"UNKNOWN: {unknown_count}"
    )


# ============================================================
# 5. SAMPLE PATHS
# ============================================================

print("\n")
print("=" * 80)
print("SAMPLE IMAGE PATHS")
print("=" * 80)

for split_name, paths in split_information.items():

    print(f"\n{split_name.upper()}")

    for path in paths[:10]:
        print(" ", path)


# ============================================================
# 6. YEAR DISTRIBUTION
# ============================================================

print("\n")
print("=" * 80)
print("YEAR DISTRIBUTION")
print("=" * 80)

for split_name, paths in split_information.items():

    years = []

    for path in paths:

        if path == "UNKNOWN":
            continue

        matches = re.findall(r"(20\d{2})", path)

        for year in matches:

            year_int = int(year)

            if 2000 <= year_int <= 2030:
                years.append(year)

    year_counts = Counter(years)

    print(f"\n{split_name.upper()}")

    if year_counts:

        for year, count in sorted(year_counts.items()):
            print(f"  {year}: {count}")

    else:

        print("  No year information detected.")


# ============================================================
# 7. FILENAME PREFIX ANALYSIS
# ============================================================

print("\n")
print("=" * 80)
print("FILENAME PREFIX ANALYSIS")
print("=" * 80)

for split_name, paths in split_information.items():

    prefixes = Counter()

    for path in paths:

        if path == "UNKNOWN":
            continue

        filename = os.path.basename(path)

        if "-" in filename:

            prefix = filename.split("-")[0]

            prefixes[prefix] += 1

    print(f"\n{split_name.upper()}")

    if prefixes:

        for prefix, count in prefixes.most_common(30):
            print(f"  {prefix}: {count}")

    else:

        print("  No filename prefixes detected.")


# ============================================================
# 8. UNIQUE FILENAMES
# ============================================================

print("\n")
print("=" * 80)
print("FILENAME OVERLAP CHECK")
print("=" * 80)

filename_sets = {}

for split_name, paths in split_information.items():

    filenames = set()

    for path in paths:

        if path == "UNKNOWN":
            continue

        filenames.add(os.path.basename(path))

    filename_sets[split_name] = filenames

    print(
        f"{split_name:12s}: "
        f"{len(filenames)} unique filenames"
    )


train_files = filename_sets.get("train", set())
val_files = filename_sets.get("validation", set())
test_files = filename_sets.get("test", set())


print("\nTrain ∩ Validation:",
      len(train_files.intersection(val_files)))

print("Train ∩ Test:",
      len(train_files.intersection(test_files)))

print("Validation ∩ Test:",
      len(val_files.intersection(test_files)))


# ============================================================
# 9. GENERALIZATION INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("GENERALIZATION INTERPRETATION")
print("=" * 80)

print("""
IMPORTANT:

This audit is intended to determine whether the Hugging Face dataset
contains enough path-level information to investigate dataset diversity.

The current Stage 2 test set is a held-out test split, but a held-out
split should not automatically be described as geographically independent.

True external generalization requires evaluation on data from a
different and independently sourced geographic region, survey campaign,
or acquisition condition that was not used during model development.

Do not change the official Stage 2 test metrics based on this audit.
""")


print("\nStage 4.5.1 audit completed.")
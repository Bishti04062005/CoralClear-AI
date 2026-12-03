import os
import zipfile
from collections import Counter


ZIP_PATH = os.path.expanduser(
    r"~\.cache\huggingface\hub\datasets--kuwaak--coral-health-classification"
)

OUTPUT_DIR = r"ml\external_data"


print("=" * 80)
print("STAGE 4.5.2.2 — EXTERNAL DATASET EXTRACTION")
print("=" * 80)


# ============================================================
# FIND total_dataset.zip
# ============================================================

zip_file = None

for root, dirs, files in os.walk(ZIP_PATH):

    for file in files:

        if file.lower() == "total_dataset.zip":

            zip_file = os.path.join(root, file)
            break

    if zip_file:
        break


if zip_file is None:

    print("\nERROR: total_dataset.zip was not found.")
    print("Expected Hugging Face cache:")
    print(ZIP_PATH)

    raise SystemExit(1)


print("\nZIP FILE FOUND:")
print(zip_file)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# EXTRACT
# ============================================================

print("\nExtracting dataset...")

with zipfile.ZipFile(zip_file, "r") as zip_ref:

    members = zip_ref.namelist()

    print(f"Files inside ZIP: {len(members)}")

    zip_ref.extractall(OUTPUT_DIR)


print("\nExtraction completed.")


# ============================================================
# FIND IMAGE FILES
# ============================================================

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
)

image_files = []

for root, dirs, files in os.walk(OUTPUT_DIR):

    for file in files:

        if file.lower().endswith(image_extensions):

            image_files.append(
                os.path.join(root, file)
            )


print("\n")
print("=" * 80)
print("EXTRACTED IMAGE COUNT")
print("=" * 80)

print(f"Total image files: {len(image_files)}")


# ============================================================
# LABEL DETECTION
# ============================================================

labels = Counter()

for path in image_files:

    filename = os.path.basename(path).lower()

    if filename.startswith("healthy"):

        labels["healthy"] += 1

    elif filename.startswith("unhealthy"):

        labels["unhealthy"] += 1

    elif filename.startswith("bleached"):

        labels["bleached"] += 1

    elif filename.startswith("dead"):

        labels["dead"] += 1

    else:

        labels["unknown"] += 1


print("\n")
print("=" * 80)
print("LABEL COUNTS")
print("=" * 80)

for label, count in labels.items():

    print(f"{label:15s}: {count}")


# ============================================================
# SAMPLE FILENAMES
# ============================================================

print("\n")
print("=" * 80)
print("SAMPLE EXTRACTED FILES")
print("=" * 80)

for path in image_files[:30]:

    print(
        os.path.relpath(
            path,
            OUTPUT_DIR
        )
    )


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("EXTRACTION COMPLETE")
print("=" * 80)

print("""
Expected approximately:

Healthy       : 661
Unhealthy     : 508
Dead          : 430
Total         : 1599

If the extracted filenames do not follow these categories,
DO NOT continue to external model evaluation yet.
""")
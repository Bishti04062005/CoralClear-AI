from pathlib import Path
from collections import Counter
import re


DATASET_DIR = Path("ml/external_data/total_dataset")

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


files = sorted(
    [
        p for p in DATASET_DIR.rglob("*")
        if p.suffix.lower() in image_extensions
    ]
)


print("=" * 80)
print("EXTERNAL DATASET SOURCE AUDIT")
print("=" * 80)

print(f"\nTotal image files: {len(files)}")


# ------------------------------------------------------------
# Filename prefixes
# ------------------------------------------------------------

prefixes = Counter()

for path in files:

    name = path.stem

    prefix = name.split("_")[0].lower()

    prefixes[prefix] += 1


print("\nFilename prefixes:")

for prefix, count in prefixes.most_common():

    print(
        f"{prefix:20s} {count}"
    )


# ------------------------------------------------------------
# Class prefixes
# ------------------------------------------------------------

classes = Counter()

for path in files:

    name = path.name.lower()

    if name.startswith("healthy_"):
        classes["healthy"] += 1

    elif name.startswith("unhealthy_"):
        classes["unhealthy"] += 1

    elif name.startswith("dead_"):
        classes["dead"] += 1

    else:
        classes["unknown"] += 1


print("\nClasses:")

for cls, count in classes.items():

    print(
        f"{cls:20s} {count}"
    )


# ------------------------------------------------------------
# Sample filenames
# ------------------------------------------------------------

print("\nSample filenames:")

for path in files[:30]:

    print(path.name)
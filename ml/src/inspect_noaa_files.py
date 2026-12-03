
from datasets import load_dataset
from pathlib import Path

DATASET_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

dataset = load_dataset(DATASET_ID)

for split_name in ["train", "validation", "test"]:
    split = dataset[split_name]

    print(f"\n{'=' * 60}")
    print("SPLIT:", split_name)

    # Inspect the underlying dataset files, if available.
    print("Dataset info:", split.info)

    print("\nFirst image metadata:")
    image_feature = split.features["image"]
    print("Image feature:", image_feature)

    # Inspect the first decoded image's attributes.
    image = split[0]["image"]
    print("Image filename:", getattr(image, "filename", None))
    print("Image format:", getattr(image, "format", None))
    print("Image size:", image.size)

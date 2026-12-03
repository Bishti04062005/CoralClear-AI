from huggingface_hub import list_repo_files

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

CLASS_NAMES = ["CORAL", "CORAL_BL"]

LABEL_MAP = {
    "CORAL": 0,
    "CORAL_BL": 1
}

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def get_image_files():
    """Get all image paths from the Hugging Face dataset."""

    files = list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )

    image_files = [
        f for f in files
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    return image_files


def get_label(file_path):
    """Extract class label from the directory name."""

    parts = file_path.split("/")

    for class_name in CLASS_NAMES:
        if class_name in parts:
            return LABEL_MAP[class_name]

    raise ValueError(f"Could not determine label for: {file_path}")


def main():

    print("=" * 60)
    print("CORAL REEF DATASET PREPARATION")
    print("=" * 60)

    image_files = get_image_files()

    print(f"\nTotal images: {len(image_files)}")

    class_counts = {
        "CORAL": 0,
        "CORAL_BL": 0
    }

    split_counts = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    for file_path in image_files:

        label = get_label(file_path)

        if label == 0:
            class_counts["CORAL"] += 1
        else:
            class_counts["CORAL_BL"] += 1

        split = file_path.split("/")[0]

        if split in split_counts:
            split_counts[split] += 1

    print("\nClass distribution:")
    print(f"CORAL    : {class_counts['CORAL']}")
    print(f"CORAL_BL : {class_counts['CORAL_BL']}")

    print("\nSplit distribution:")
    for split, count in split_counts.items():
        print(f"{split:8}: {count}")

    print("\nLabel mapping:")
    for class_name, label in LABEL_MAP.items():
        print(f"{label} -> {class_name}")

    print("\nDataset preparation successful!")


if __name__ == "__main__":
    main()
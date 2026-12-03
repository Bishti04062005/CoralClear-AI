from datasets import load_dataset, Image
import os

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

CLASS_NAMES = {
    "CORAL": 0,
    "CORAL_BL": 1
}


def get_label_from_path(image_path):
    """
    Extract class label from the image path.
    """

    normalized_path = image_path.replace("\\", "/")

    if "/CORAL_BL/" in normalized_path:
        return 1

    elif "/CORAL/" in normalized_path:
        return 0

    else:
        raise ValueError(
            f"Could not determine class from path: {image_path}"
        )


def process_split(dataset, split_name):
    """
    Extract image paths and labels from a dataset split.
    """

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} DATASET")
    print("=" * 60)

    dataset = dataset.cast_column(
        "image",
        Image(decode=False)
    )

    image_paths = []
    labels = []

    for i in range(len(dataset)):

        image_info = dataset[i]["image"]

        image_path = image_info["path"]

        label = get_label_from_path(image_path)

        image_paths.append(image_path)
        labels.append(label)

    print(f"Total images : {len(image_paths)}")
    print(f"CORAL        : {labels.count(0)}")
    print(f"CORAL_BL     : {labels.count(1)}")

    print("\nFirst 3 examples:")

    for i in range(min(3, len(image_paths))):
        print(
            f"{i}: "
            f"label={labels[i]} | "
            f"path={image_paths[i]}"
        )

    return image_paths, labels


def main():

    print("=" * 60)
    print("CREATING LABELED CORAL DATASET")
    print("=" * 60)

    print("\nLoading dataset...")

    dataset = load_dataset(REPO_ID)

    print("\nDataset loaded successfully.")

    train_paths, train_labels = process_split(
        dataset["train"],
        "train"
    )

    val_paths, val_labels = process_split(
        dataset["validation"],
        "validation"
    )

    test_paths, test_labels = process_split(
        dataset["test"],
        "test"
    )

    print("\n" + "=" * 60)
    print("FINAL DATASET SUMMARY")
    print("=" * 60)

    print(
        f"\nTrain      : {len(train_paths)} images"
    )

    print(
        f"Validation : {len(val_paths)} images"
    )

    print(
        f"Test       : {len(test_paths)} images"
    )

    print("\nClass mapping:")

    print(
        "0 → CORAL → Healthy Hard Coral"
    )

    print(
        "1 → CORAL_BL → Bleached Hard Coral"
    )

    print("\nLabel creation successful!")


if __name__ == "__main__":
    main()
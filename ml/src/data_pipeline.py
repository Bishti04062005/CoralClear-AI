import tensorflow as tf
from datasets import load_dataset, Image

# ============================================================
# CONFIGURATION
# ============================================================

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "Healthy Hard Coral",
    "Bleached Hard Coral"
]


# ============================================================
# LOAD IMAGE PATHS + LABELS
# ============================================================

def load_split(split_name):

    print(f"Loading {split_name} dataset...")

    dataset = load_dataset(
        REPO_ID,
        split=split_name
    )

    # We need the actual cached image path
    dataset = dataset.cast_column(
        "image",
        Image(decode=False)
    )

    image_paths = []
    labels = []

    for i in range(len(dataset)):

        image_info = dataset[i]["image"]

        image_path = image_info["path"]

        normalized_path = image_path.replace("\\", "/")

        if "/CORAL_BL/" in normalized_path:
            label = 1

        elif "/CORAL/" in normalized_path:
            label = 0

        else:
            raise ValueError(
                f"Unknown class in path: {image_path}"
            )

        image_paths.append(image_path)
        labels.append(label)

    return image_paths, labels


# ============================================================
# IMAGE LOADING FUNCTION
# ============================================================

def load_and_preprocess_image(image_path, label):

    # Read image file
    image = tf.io.read_file(image_path)

    # Decode PNG/JPEG/etc.
    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    # Set shape because decode_image can have unknown shape
    image.set_shape(
        [None, None, 3]
    )

    # Resize
    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    # Convert to float
    image = tf.cast(
        image,
        tf.float32
    )


    return image, label


# ============================================================
# CREATE TF.DATA DATASET
# ============================================================

def create_tf_dataset(
    image_paths,
    labels,
    shuffle=False
):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            image_paths,
            labels
        )
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CORAL REEF TENSORFLOW DATA PIPELINE")
    print("=" * 60)

    # Load paths and labels
    train_paths, train_labels = load_split("train")

    val_paths, val_labels = load_split("validation")

    test_paths, test_labels = load_split("test")

    print("\nDataset sizes:")

    print(
        f"Train      : {len(train_paths)}"
    )

    print(
        f"Validation : {len(val_paths)}"
    )

    print(
        f"Test       : {len(test_paths)}"
    )

    # Create TensorFlow datasets
    train_dataset = create_tf_dataset(
        train_paths,
        train_labels,
        shuffle=True
    )

    val_dataset = create_tf_dataset(
        val_paths,
        val_labels,
        shuffle=False
    )

    test_dataset = create_tf_dataset(
        test_paths,
        test_labels,
        shuffle=False
    )

    print("\nTensorFlow datasets created successfully!")

    print("\nChecking one batch...")

    for images, labels in train_dataset.take(1):

        print(
            "Image batch shape:",
            images.shape
        )

        print(
            "Label batch shape:",
            labels.shape
        )

        print(
            "Image data type:",
            images.dtype
        )

        print(
            "Label data type:",
            labels.dtype
        )

        print(
            "Minimum pixel value:",
            tf.reduce_min(images).numpy()
        )

        print(
            "Maximum pixel value:",
            tf.reduce_max(images).numpy()
        )

        print(
            "First 10 labels:",
            labels[:10].numpy()
        )

    print("\nPipeline test successful!")

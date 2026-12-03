from datasets import load_dataset, Image

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

print("Loading training dataset...")

dataset = load_dataset(
    REPO_ID,
    split="train"
)

print("\nOriginal image feature:")
print(dataset.features["image"])

print("\nChanging image decoding to False...")

dataset = dataset.cast_column(
    "image",
    Image(decode=False)
)

print("\nFirst 5 image records:")
print("=" * 60)

for i in range(5):
    image_info = dataset[i]["image"]

    print(f"\nImage {i}:")
    print(image_info)

print("\nDone.")
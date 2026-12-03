from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset")
print("Loading dataset...")

print("\n========== DATASET STRUCTURE ==========")
print(ds)

print("\n========== SPLITS ==========")
print(ds.keys())

for split_name in ds.keys():

    print(f"\n========== {split_name.upper()} ==========")

    dataset = ds[split_name]

    print("Number of images:", len(dataset))
    print("Features:", dataset.features)

    print("\nFirst sample:")
    sample = dataset[0]

    print(sample)

    image = sample["image"]

    print("\nImage size:", image.size)
    print("Image mode:", image.mode)

    print("\nImage object type:", type(image))
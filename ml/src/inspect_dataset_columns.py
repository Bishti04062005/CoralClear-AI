from datasets import load_dataset

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

dataset = load_dataset(REPO_ID)

for split_name in ["train", "validation", "test"]:

    ds = dataset[split_name]

    print("=" * 60)
    print(split_name.upper())
    print("=" * 60)

    print("Columns:")
    print(ds.column_names)

    print("\nFeatures:")
    print(ds.features)

    print("\nFirst example:")
    print(ds[0])

    print()
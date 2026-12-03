
from datasets import load_dataset

DATASET_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

dataset = load_dataset(DATASET_ID)

print("\nSPLITS:", list(dataset.keys()))

for split_name in dataset.keys():
    split = dataset[split_name]

    print(f"\n{'=' * 50}")
    print("SPLIT:", split_name)
    print("ROWS:", len(split))
    print("COLUMNS:", split.column_names)
    print("FEATURES:", split.features)

    print("\nFIRST THREE EXAMPLES:")
    for i in range(min(3, len(split))):
        example = split[i]
        print(f"\nExample {i}:")
        for key, value in example.items():
            if key == "image":
                print("image type:", type(value))
                print("image object:", repr(value)[:300])
            else:
                print(key, "=", repr(value)[:500])

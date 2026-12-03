from datasets import load_dataset

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

print("Loading dataset...")

dataset = load_dataset(REPO_ID)

print("\nDataset loaded successfully!")
print(dataset)

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()}:")
    print("Images:", len(dataset[split]))
    print("Features:", dataset[split].features)
from huggingface_hub import list_repo_files

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

files = list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

image_extensions = (".png", ".jpg", ".jpeg", ".webp")

images = [
    f for f in files
    if f.lower().endswith(image_extensions)
]

splits = ["train", "val", "test"]
classes = ["CORAL", "CORAL_BL"]

print("=" * 60)
print("CORAL BLEACHING DATASET - CLASS DISTRIBUTION")
print("=" * 60)

total = 0

for split in splits:
    print(f"\n{split.upper()}")

    split_total = 0

    for class_name in classes:
        count = sum(
            1
            for f in images
            if f.startswith(f"{split}/{class_name}/")
        )

        print(f"  {class_name:10} : {count}")

        split_total += count

    print(f"  {'TOTAL':10} : {split_total}")

    total += split_total

print("\n" + "=" * 60)
print(f"TOTAL IMAGES : {total}")
print("=" * 60)
from huggingface_hub import list_repo_files

REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

print("Checking files in Hugging Face dataset...\n")

files = list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

print("========== DATASET FILES ==========")

for file in files:
    print(file)

print("\nTotal files:", len(files))
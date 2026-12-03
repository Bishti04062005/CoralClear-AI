from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub import list_repo_files


REPO_ID = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"

OUTPUT_DIR = Path("ml/data")

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def main():

    print("=" * 60)
    print("DOWNLOADING CORAL BLEACHING DATASET")
    print("=" * 60)

    files = list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )

    image_files = [
        f for f in files
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    print(f"\nTotal images to download: {len(image_files)}")

    for index, file_path in enumerate(image_files, start=1):

        local_path = OUTPUT_DIR / file_path

        local_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if local_path.exists():
            print(
                f"[{index}/{len(image_files)}] "
                f"Already exists: {file_path}"
            )
            continue

        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=file_path,
            repo_type="dataset",
            local_dir=str(OUTPUT_DIR)
        )

        print(
            f"[{index}/{len(image_files)}] "
            f"Downloaded: {file_path}"
        )

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
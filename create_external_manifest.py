
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT / "ml" / "external_validation"
OUTPUT = EXTERNAL / "metadata"

OUTPUT.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://huggingface.co/datasets/"
    "esahit/coral-health-classification"
)

records = []
errors = []

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


extensions = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

for folder_label, class_index in [
    ("healthy", 0),
    ("bleached", 1)
]:

    folder = EXTERNAL / folder_label

    if not folder.exists():
        raise FileNotFoundError(folder)

    for path in sorted(folder.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        filename = path.name
        parts = filename.lower().split("_")

        if len(parts) < 3:
            errors.append({
                "filename": filename,
                "reason": "Unexpected filename format"
            })
            continue

        filename_label = parts[0]
        source = parts[1]

        expected_label = (
            "healthy" if folder_label == "healthy"
            else "unhealthy"
        )

        if filename_label != expected_label:
            errors.append({
                "filename": filename,
                "reason": "Folder and filename label mismatch"
            })
            continue

        if source not in {"bu", "hbd"}:
            errors.append({
                "filename": filename,
                "reason": f"Unexpected source identifier: {source}"
            })
            continue

        try:
            image_hash = sha256_file(path)

            records.append({
                "image_id": path.stem,
                "filename": filename,
                "filepath": str(path.relative_to(ROOT)),
                "true_label": folder_label,
                "class_index": class_index,
                "filename_source": source.upper(),
                "documented_source_name": (
                    "BHD" if source == "hbd" else "BU"
                ),
                "label_provenance": (
                    "Dataset-provided filename label"
                ),
                "annotation_independently_verified": False,
                "dataset_url": DATASET_URL,
                "license_declaration": (
                    "CC; exact version not specified"
                ),
                "license_verification": "Pending",
                "sha256": image_hash
            })

        except Exception as exc:
            errors.append({
                "filename": filename,
                "reason": str(exc)
            })


manifest = pd.DataFrame(records)

if manifest.empty:
    raise RuntimeError("No valid images were added.")

# Validate expected class and source counts.
expected = {
    ("healthy", "BU"): 124,
    ("healthy", "HBD"): 537,
    ("bleached", "BU"): 134,
    ("bleached", "HBD"): 374
}

actual = (
    manifest.groupby(["true_label", "filename_source"])
    .size()
    .to_dict()
)

print("\nSOURCE COUNT VALIDATION")

for key, expected_count in expected.items():
    actual_count = actual.get(key, 0)
    status = "PASS" if actual_count == expected_count else "CHECK"

    print(
        f"{key}: {actual_count}/{expected_count} [{status}]"
    )

if len(manifest) != 1169:
    raise RuntimeError(
        f"Expected 1169 images, found {len(manifest)}"
    )

if errors:
    pd.DataFrame(errors).to_csv(
        OUTPUT / "external_manifest_errors.csv",
        index=False
    )
    raise RuntimeError(
        f"{len(errors)} errors found. Review external_manifest_errors.csv"
    )

manifest_file = OUTPUT / "external_validation_manifest.csv"

manifest.to_csv(manifest_file, index=False)

print("\n" + "=" * 55)
print("EXTERNAL VALIDATION MANIFEST CREATED")
print("=" * 55)

print("Total images:", len(manifest))
print("Healthy:", (manifest["true_label"] == "healthy").sum())
print("Bleached:", (manifest["true_label"] == "bleached").sum())
print("Unique SHA256 hashes:", manifest["sha256"].nunique())
print("Errors:", len(errors))

print("\nSaved:", manifest_file)
print("\nManifest generation completed successfully.")

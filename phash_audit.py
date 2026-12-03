
from pathlib import Path
import numpy as np
import pandas as pd
import imagehash
from PIL import Image

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

MANIFEST = ROOT / "ml/experiments/E1_CLAHE/manifest.csv"
EXTERNAL = ROOT / "ml/external_validation"
OUTPUT = EXTERNAL / "metadata"

OUTPUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# PERCEPTUAL HASH FUNCTION
# --------------------------------------------------

def calculate_phash(path):
    with Image.open(path) as img:
        return int(str(imagehash.phash(img.convert("RGB"))), 16)


# --------------------------------------------------
# LOAD IMAGE PATHS
# --------------------------------------------------

print("Loading NOAA manifest...")

df = pd.read_csv(MANIFEST)

if "original_path" not in df.columns:
    raise ValueError("Manifest has no original_path column.")

noaa_paths = sorted(set(
    str(p) for p in df["original_path"].dropna()
))

external_files = []

for label in ["healthy", "bleached"]:
    folder = EXTERNAL / label

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp",
            ".tif", ".tiff", ".webp"
        }:
            external_files.append((path, label))

print("NOAA images:", len(noaa_paths))
print("External images:", len(external_files))


# --------------------------------------------------
# HASH NOAA IMAGES
# --------------------------------------------------

print("\nHashing original NOAA images...")

noaa_hashes = []
noaa_valid_paths = []
errors = []

for i, path in enumerate(noaa_paths, 1):
    try:
        noaa_hashes.append(calculate_phash(path))
        noaa_valid_paths.append(path)

    except Exception as exc:
        errors.append({
            "dataset": "NOAA",
            "path": path,
            "error": str(exc)
        })

    if i % 1000 == 0:
        print(f"NOAA processed: {i}/{len(noaa_paths)}")


# --------------------------------------------------
# HASH EXTERNAL IMAGES
# --------------------------------------------------

print("\nHashing external images...")

external_hashes = []
external_valid_files = []

for i, (path, label) in enumerate(external_files, 1):
    try:
        external_hashes.append(calculate_phash(path))
        external_valid_files.append((str(path), label))

    except Exception as exc:
        errors.append({
            "dataset": "External",
            "path": str(path),
            "error": str(exc)
        })

    if i % 200 == 0:
        print(f"External processed: {i}/{len(external_files)}")

if not noaa_hashes or not external_hashes:
    raise RuntimeError("No valid hashes available for comparison.")


# --------------------------------------------------
# HAMMING DISTANCE COMPARISON
# --------------------------------------------------

print("\nComparing perceptual hashes...")

noaa_array = np.asarray(noaa_hashes, dtype=np.uint64)
external_array = np.asarray(external_hashes, dtype=np.uint64)

popcount = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)

candidate_rows = []
nearest_rows = []

for start in range(0, len(external_array), 16):

    end = min(start + 16, len(external_array))

    xor = (
        external_array[start:end, None]
        ^ noaa_array[None, :]
    )

    byte_view = xor.view(np.uint8).reshape(
        end - start, len(noaa_array), 8
    )

    distances = popcount[byte_view].sum(axis=2)

    for local_idx in range(end - start):

        ext_idx = start + local_idx
        ext_path, label = external_valid_files[ext_idx]

        min_distance = int(distances[local_idx].min())
        nearest_idx = int(distances[local_idx].argmin())

        nearest_rows.append({
            "external_path": ext_path,
            "external_label": label,
            "nearest_noaa_path": noaa_valid_paths[nearest_idx],
            "phash_distance": min_distance
        })

        matches = np.where(distances[local_idx] <= 8)[0]

        for match_idx in matches:

            candidate_rows.append({
                "external_path": ext_path,
                "external_label": label,
                "noaa_path": noaa_valid_paths[int(match_idx)],
                "phash_distance": int(
                    distances[local_idx, match_idx]
                )
            })

    if end % 200 == 0 or end == len(external_array):
        print(
            f"Compared external images: "
            f"{end}/{len(external_array)}"
        )


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

nearest_df = pd.DataFrame(nearest_rows)
candidate_df = pd.DataFrame(candidate_rows)

nearest_file = OUTPUT / "noaa_external_phash_nearest_matches.csv"
candidate_file = OUTPUT / "noaa_external_phash_candidates.csv"
error_file = OUTPUT / "noaa_external_phash_errors.csv"

nearest_df.to_csv(nearest_file, index=False)
candidate_df.to_csv(candidate_file, index=False)

pd.DataFrame(
    errors,
    columns=["dataset", "path", "error"]
).to_csv(error_file, index=False)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

close_4 = nearest_df[
    nearest_df["phash_distance"] <= 4
]

close_8 = nearest_df[
    nearest_df["phash_distance"] <= 8
]

print("\n" + "=" * 60)
print("NOAA VS EXTERNAL PERCEPTUAL HASH AUDIT")
print("=" * 60)

print("NOAA successfully hashed:", len(noaa_valid_paths))
print("External successfully hashed:", len(external_valid_files))
print("Hashing errors:", len(errors))

print("Nearest distance <= 4:", len(close_4))
print("Nearest distance <= 8:", len(close_8))

print(
    "Candidate pairs <= 8:",
    len(candidate_df)
)

print("\nDistance distribution:")
print(nearest_df["phash_distance"].describe())

print("\nREPORTS SAVED:")
print(nearest_file)
print(candidate_file)
print(error_file)

print("\nAUDIT COMPLETE")
print("Review candidates manually; similarity is not proof of duplication.")

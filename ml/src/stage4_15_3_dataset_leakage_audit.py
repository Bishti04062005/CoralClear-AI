
from pathlib import Path
from collections import defaultdict
import hashlib
import pandas as pd

ROOT = Path(".")
EXP = ROOT / "ml" / "experiments"

MANIFESTS = {
    "E1_CLAHE": EXP / "E1_CLAHE" / "manifest.csv",
    "E2_LAB": EXP / "E2_LAB" / "manifest.csv",
    "E3_DCP": EXP / "E3_DCP" / "manifest.csv",
}

OUTPUT = EXP / "Stage4_14_Manuscript_Validation" / "dataset_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SPLITS = {
    "train": 7292,
    "validation": 1562,
    "test": 1565,
}

EXPECTED_CLASSES = {
    0: 6488,
    1: 3931,
}

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def normalize_path(value):
    return str(value).strip().replace("/", "\\").lower()

def source_column(df):
    if "original_path" in df.columns:
        return "original_path"
    if "source_path" in df.columns:
        return "source_path"
    raise ValueError("No original/source path column found.")

print("=" * 75)
print("STAGE 4.15.3 - DATASET LEAKAGE AUDIT")
print("=" * 75)

loaded = {}

# ------------------------------------------------------------
# 1. LOAD AND VALIDATE MANIFESTS
# ------------------------------------------------------------

for name, path in MANIFESTS.items():

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    col = source_column(df)

    required = {"split", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{name}: missing required columns")

    df["source_normalized"] = df[col].apply(normalize_path)
    df["split"] = df["split"].astype(str).str.lower().str.strip()
    df["label"] = df["label"].astype(int)

    if df["source_normalized"].duplicated().any():
        duplicates = df[df["source_normalized"].duplicated(False)]
        raise ValueError(
            f"{name}: duplicate source paths inside manifest:\n"
            f"{duplicates.head(10)}"
        )

    loaded[name] = df

    print(f"\n{name}")
    print("Total rows:", len(df))
    print("Source path column:", col)
    print("Split counts:")
    print(df["split"].value_counts().to_string())
    print("Class counts:")
    print(df["label"].value_counts().sort_index().to_string())

# ------------------------------------------------------------
# 2. EXPECTED SPLIT AND CLASS COUNTS
# ------------------------------------------------------------

count_rows = []

print("\n" + "=" * 75)
print("SPLIT AND CLASS COUNT VALIDATION")
print("=" * 75)

for name, df in loaded.items():

    for split, expected in EXPECTED_SPLITS.items():
        observed = int((df["split"] == split).sum())
        passed = observed == expected

        count_rows.append({
            "Manifest": name,
            "Check": f"{split}_count",
            "Expected": expected,
            "Observed": observed,
            "Pass": passed,
        })

        print(
            f"{name:12s} {split:12s} "
            f"expected={expected} observed={observed} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    for label, expected in EXPECTED_CLASSES.items():
        observed = int((df["label"] == label).sum())
        passed = observed == expected

        count_rows.append({
            "Manifest": name,
            "Check": f"class_{label}_count",
            "Expected": expected,
            "Observed": observed,
            "Pass": passed,
        })

        print(
            f"{name:12s} class={label} "
            f"expected={expected} observed={observed} "
            f"{'PASS' if passed else 'FAIL'}"
        )

# ------------------------------------------------------------
# 3. SOURCE PATH OVERLAP BETWEEN SPLITS
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("SOURCE PATH OVERLAP BETWEEN SPLITS")
print("=" * 75)

overlap_rows = []

for name, df in loaded.items():

    split_sets = {
        split: set(
            df.loc[df["split"] == split, "source_normalized"]
        )
        for split in EXPECTED_SPLITS
    }

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:

        overlap = split_sets[first] & split_sets[second]

        overlap_rows.append({
            "Manifest": name,
            "Split_1": first,
            "Split_2": second,
            "Overlapping_Source_Paths": len(overlap),
        })

        print(
            f"{name:12s} {first} vs {second}: "
            f"{len(overlap)} overlapping paths"
        )

# ------------------------------------------------------------
# 4. COMPARE SOURCE ASSIGNMENTS ACROSS MANIFESTS
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("CROSS-MANIFEST SOURCE ASSIGNMENT CHECK")
print("=" * 75)

reference_name = "E1_CLAHE"
reference = loaded[reference_name].set_index("source_normalized")

assignment_rows = []

for name, df in loaded.items():

    current = df.set_index("source_normalized")

    same_sources = set(reference.index) == set(current.index)

    common = reference.index.intersection(current.index)

    same_split = (
        reference.loc[common, "split"].to_numpy()
        == current.loc[common, "split"].to_numpy()
    ).all()

    same_label = (
        reference.loc[common, "label"].to_numpy()
        == current.loc[common, "label"].to_numpy()
    ).all()

    assignment_rows.append({
        "Manifest": name,
        "Same_Source_Set_As_E1": same_sources,
        "Same_Split_Assignments": same_split,
        "Same_Labels": same_label,
        "Common_Sources": len(common),
    })

    print(
        f"{name:12s} "
        f"sources={same_sources} "
        f"splits={same_split} "
        f"labels={same_label} "
        f"common={len(common)}"
    )

# ------------------------------------------------------------
# 5. EXACT DUPLICATE CONTENT CHECK USING SHA-256
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("EXACT IMAGE DUPLICATE CHECK")
print("=" * 75)

# Use E1 source paths as the unique original image inventory.
base = loaded["E1_CLAHE"]

hash_to_records = defaultdict(list)
missing_files = []
hashed_files = 0

for index, row in base.iterrows():

    source = Path(str(row["original_path"]))

    if not source.is_file():
        missing_files.append(str(source))
        continue

    try:
        digest = sha256_file(source)
        hashed_files += 1

        hash_to_records[digest].append({
            "source_path": str(source),
            "split": row["split"],
            "label": int(row["label"]),
        })

    except Exception as exc:
        missing_files.append(f"{source} | ERROR: {exc}")

cross_split_duplicates = []

for digest, records in hash_to_records.items():

    splits = sorted(set(record["split"] for record in records))

    if len(records) > 1 and len(splits) > 1:
        cross_split_duplicates.append({
            "sha256": digest,
            "splits": ";".join(splits),
            "count": len(records),
            "source_paths": " || ".join(
                record["source_path"] for record in records
            ),
        })

print("Unique source records:", len(base))
print("Files successfully hashed:", hashed_files)
print("Missing/unreadable files:", len(missing_files))
print("Exact duplicate hashes across splits:",
      len(cross_split_duplicates))

if missing_files:
    print("\nFirst 10 missing/unreadable paths:")
    for item in missing_files[:10]:
        print(item)

# ------------------------------------------------------------
# 6. SAVE AUDIT RESULTS
# ------------------------------------------------------------

pd.DataFrame(count_rows).to_csv(
    OUTPUT / "split_class_count_audit.csv",
    index=False
)

pd.DataFrame(overlap_rows).to_csv(
    OUTPUT / "source_path_overlap_audit.csv",
    index=False
)

pd.DataFrame(assignment_rows).to_csv(
    OUTPUT / "cross_manifest_assignment_audit.csv",
    index=False
)

pd.DataFrame(cross_split_duplicates).to_csv(
    OUTPUT / "cross_split_exact_duplicates.csv",
    index=False
)

pd.DataFrame({
    "Missing_or_Unreadable_Path": missing_files
}).to_csv(
    OUTPUT / "missing_source_files.csv",
    index=False
)

print("\n" + "=" * 75)
print("AUDIT SUMMARY")
print("=" * 75)

print("Split/class checks passed:",
      sum(row["Pass"] for row in count_rows),
      "/", len(count_rows))

print("Cross-split path overlaps:",
      sum(row["Overlapping_Source_Paths"] for row in overlap_rows))

print("Exact cross-split duplicates:",
      len(cross_split_duplicates))

print("Missing/unreadable source files:",
      len(missing_files))

print("\nAudit outputs:", OUTPUT)
print("STAGE 4.15.3 COMPLETE")

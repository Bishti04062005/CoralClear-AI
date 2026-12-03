
import pandas as pd
from pathlib import Path

base = Path("ml/experiments")

files = {
    "E1": base / "E1_CLAHE/manifest.csv",
    "E2": base / "E2_LAB/manifest.csv",
    "E3": base / "E3_DCP/manifest.csv",
}

manifests = {}

for name, path in files.items():
    df = pd.read_csv(path)
    df = df[df["split"] == "test"].reset_index(drop=True)

    if name == "E1":
        source_col = "original_path"
    else:
        source_col = "source_path"

    manifests[name] = pd.DataFrame({
        "source": df[source_col].astype(str),
        "label": df["label"].astype(int)
    })

print("\n========== COMPLETE ALIGNMENT CHECK ==========")

reference = manifests["E1"]

for name in ["E2", "E3"]:
    current = manifests[name]

    same_paths = reference["source"].equals(current["source"])
    same_labels = reference["label"].equals(current["label"])

    print(f"\nE1 vs {name}")
    print("Same image order:", same_paths)
    print("Same labels:", same_labels)
    print("Reference rows:", len(reference))
    print("Compared rows:", len(current))

print("\n========== ALIGNMENT COMPLETE ==========")

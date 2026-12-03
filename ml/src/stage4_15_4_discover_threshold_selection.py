
from pathlib import Path
import re
import json

ROOT = Path(".")
SEARCH_DIRS = [
    ROOT / "ml" / "src",
    ROOT / "ml" / "models",
    ROOT / "ml" / "experiments",
]

KEYWORDS = [
    "threshold",
    "best_threshold",
    "optimal_threshold",
    "val_probabilities",
    "validation",
    "max_f1",
    "f1_score",
]

print("=" * 75)
print("STAGE 4.15.4 - THRESHOLD SELECTION DISCOVERY")
print("=" * 75)

# ------------------------------------------------------------
# 1. SEARCH PYTHON SOURCE FILES
# ------------------------------------------------------------

print("\nSOURCE CODE REFERENCES")

for folder in SEARCH_DIRS:
    if not folder.exists():
        continue

    for path in folder.rglob("*.py"):
        try:
            lines = path.read_text(
                encoding="utf-8",
                errors="ignore"
            ).splitlines()
        except Exception:
            continue

        matches = []

        for number, line in enumerate(lines, 1):
            if any(word in line.lower() for word in KEYWORDS):
                matches.append((number, line.strip()))

        if matches:
            print(f"\nFILE: {path}")

            for number, line in matches:
                print(f"  {number}: {line[:220]}")

# ------------------------------------------------------------
# 2. SEARCH JSON METADATA
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("JSON THRESHOLD METADATA")
print("=" * 75)

for folder in SEARCH_DIRS:
    if not folder.exists():
        continue

    for path in folder.rglob("*.json"):
        try:
            data = json.loads(
                path.read_text(encoding="utf-8")
            )
        except Exception:
            continue

        text = json.dumps(data).lower()

        if "threshold" in text:
            print(f"\nFILE: {path}")

            if isinstance(data, dict):
                for key, value in data.items():
                    if "threshold" in str(key).lower():
                        print(f"  {key}: {value}")

                    elif isinstance(value, dict):
                        for subkey, subvalue in value.items():
                            if "threshold" in str(subkey).lower():
                                print(
                                    f"  {key}.{subkey}: {subvalue}"
                                )

# ------------------------------------------------------------
# 3. SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("DISCOVERY COMPLETE")
print("=" * 75)

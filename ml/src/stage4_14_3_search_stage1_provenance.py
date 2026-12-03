
from pathlib import Path

ROOT = Path(".")
TARGETS = {
    "test_labels.npy",
    "test_predictions.npy",
    "test_probabilities.npy",
}

print("=" * 65)
print("SEARCHING PROJECT FOR GENERIC ARRAY REFERENCES")
print("=" * 65)

for folder in [ROOT / "ml", ROOT / "notebooks", ROOT / "scripts"]:
    if not folder.exists():
        continue

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".py", ".ipynb", ".txt", ".log", ".json", ".md"
        }:
            continue

        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        matches = [
            (i, line.strip())
            for i, line in enumerate(content.splitlines(), 1)
            if any(name in line for name in TARGETS)
        ]

        if matches:
            print(f"\nFILE: {path}")
            for line_no, line in matches:
                print(f"  Line {line_no}: {line[:250]}")

print("\n" + "=" * 65)
print("POSSIBLE STAGE 1 EVALUATION SCRIPTS")
print("=" * 65)

for path in (ROOT / "ml" / "src").rglob("*.py"):
    name = path.name.lower()
    if any(term in name for term in ["stage1", "baseline", "evaluate", "test"]):
        print(path)

print("\nSEARCH COMPLETE")

from pathlib import Path
import json
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "ml"
    / "experiments"
    / "Stage4_14_Manuscript_Validation"
    / "prediction_order_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report = {
    "stage": "Stage 4.15.6 - Test Prediction Order and Provenance",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "test_sample_count": 1565,
    "models": {
        "Stage1": {
            "status": "CONFIRMED",
            "evidence": [
                "evaluate.py loads the original test split",
                "create_tf_dataset uses shuffle=False",
                "Generic test labels match the common test-label order"
            ],
            "path_verification": "Source-code ordering verified; no independent per-image path array comparison"
        },
        "Stage2": {
            "status": "CONFIRMED",
            "evidence": [
                "evaluate_stage2.py loads the original test split",
                "create_tf_dataset uses shuffle=False",
                "Stage2 test labels match the common test-label order"
            ],
            "path_verification": "Source-code ordering verified; no independent per-image path array comparison"
        },
        "A1_No_Augmentation": {
            "status": "CONFIRMED",
            "evidence": [
                "prepare_split iterates through the original split sequentially",
                "Test dataset is created with training=False",
                "No test-time shuffle is applied",
                "Saved test labels exactly match original test labels",
                "All probabilities are finite"
            ],
            "path_verification": "Source-code ordering verified; no independent per-image path array comparison"
        },
        "A2_Frozen_No_Augmentation": {
            "status": "CONFIRMED",
            "evidence": [
                "prepare_split iterates through the original split sequentially",
                "make_dataset applies shuffle only when training=True",
                "Test dataset is created with training=False",
                "Saved test labels exactly match original test labels",
                "All probabilities are finite",
                "Probability range: 0.0016224 to 0.9984559"
            ],
            "path_verification": "Source-code ordering verified; no independent per-image path array comparison"
        },
        "E1_CLAHE": {
            "status": "CONFIRMED",
            "evidence": [
                "Manifest original_path test rows exactly match original test image paths",
                "Labels match in exact order",
                "Evaluation dataset does not shuffle"
            ],
            "path_verification": "Direct per-image source-path comparison passed"
        },
        "E2_LAB": {
            "status": "CONFIRMED",
            "evidence": [
                "Manifest source_path test rows exactly match original test image paths",
                "Labels match in exact order",
                "Generated filenames match evaluation sorting order"
            ],
            "path_verification": "Direct per-image source-path comparison passed"
        },
        "E3_DCP": {
            "status": "CONFIRMED",
            "evidence": [
                "Manifest source_path test rows exactly match original test image paths",
                "Labels match in exact order",
                "Output filenames match evaluation order",
                "Evaluation dataset does not shuffle"
            ],
            "path_verification": "Direct per-image source-path comparison passed"
        }
    },
    "limitations": [
        "Stage1, Stage2, A1 and A2 do not have independent per-image path arrays compared against the original test split in this audit.",
        "Their ordering is supported by source-code inspection and exact label-order matching.",
        "E1, E2 and E3 have direct per-image source-path comparisons.",
        "This audit does not establish independence of images from the same coral colony or exclude near-duplicate images."
    ]
}

json_path = OUTPUT_DIR / "stage4_15_6_prediction_order_audit.json"
md_path = OUTPUT_DIR / "stage4_15_6_prediction_order_audit.md"

json_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

lines = [
    "# Stage 4.15.6 - Test Prediction Order and Provenance Audit",
    "",
    f"Generated: {report['generated_at']}",
    "",
    "## Summary",
    "",
    "**7 of 7 models have confirmed test prediction ordering.**",
    "",
    "| Model | Status | Image-path evidence |",
    "|---|---|---|"
]

for name, details in report["models"].items():
    lines.append(
        f"| {name} | {details['status']} | {details['path_verification']} |"
    )

for name, details in report["models"].items():
    lines.extend(["", f"## {name}", ""])
    for item in details["evidence"]:
        lines.append(f"- {item}")

lines.extend(["", "## Limitations", ""])
for item in report["limitations"]:
    lines.append(f"- {item}")

md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("Stage 4.15.6 audit report created.")
print("JSON:", json_path)
print("Markdown:", md_path)
print("Models documented:", len(report["models"]))
print("Confirmed:", sum(
    item["status"] == "CONFIRMED"
    for item in report["models"].values()
))

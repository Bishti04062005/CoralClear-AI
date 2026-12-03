# Stage 4.15.6 - Test Prediction Order and Provenance Audit

Generated: 2026-11-30T19:16:06

## Summary

**7 of 7 models have confirmed test prediction ordering.**

| Model | Status | Image-path evidence |
|---|---|---|
| Stage1 | CONFIRMED | Source-code ordering verified; no independent per-image path array comparison |
| Stage2 | CONFIRMED | Source-code ordering verified; no independent per-image path array comparison |
| A1_No_Augmentation | CONFIRMED | Source-code ordering verified; no independent per-image path array comparison |
| A2_Frozen_No_Augmentation | CONFIRMED | Source-code ordering verified; no independent per-image path array comparison |
| E1_CLAHE | CONFIRMED | Direct per-image source-path comparison passed |
| E2_LAB | CONFIRMED | Direct per-image source-path comparison passed |
| E3_DCP | CONFIRMED | Direct per-image source-path comparison passed |

## Stage1

- evaluate.py loads the original test split
- create_tf_dataset uses shuffle=False
- Generic test labels match the common test-label order

## Stage2

- evaluate_stage2.py loads the original test split
- create_tf_dataset uses shuffle=False
- Stage2 test labels match the common test-label order

## A1_No_Augmentation

- prepare_split iterates through the original split sequentially
- Test dataset is created with training=False
- No test-time shuffle is applied
- Saved test labels exactly match original test labels
- All probabilities are finite

## A2_Frozen_No_Augmentation

- prepare_split iterates through the original split sequentially
- make_dataset applies shuffle only when training=True
- Test dataset is created with training=False
- Saved test labels exactly match original test labels
- All probabilities are finite
- Probability range: 0.0016224 to 0.9984559

## E1_CLAHE

- Manifest original_path test rows exactly match original test image paths
- Labels match in exact order
- Evaluation dataset does not shuffle

## E2_LAB

- Manifest source_path test rows exactly match original test image paths
- Labels match in exact order
- Generated filenames match evaluation sorting order

## E3_DCP

- Manifest source_path test rows exactly match original test image paths
- Labels match in exact order
- Output filenames match evaluation order
- Evaluation dataset does not shuffle

## Limitations

- Stage1, Stage2, A1 and A2 do not have independent per-image path arrays compared against the original test split in this audit.
- Their ordering is supported by source-code inspection and exact label-order matching.
- E1, E2 and E3 have direct per-image source-path comparisons.
- This audit does not establish independence of images from the same coral colony or exclude near-duplicate images.

# Stage 4.16.6 — Research Limitations and Threats to Validity

## 1. Dataset Representativeness and Generalization

The experiments use one held-out test split from the NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset. Geographic, temporal, and environmental independence of test images has not been established. The results therefore do not demonstrate generalization across all coral species, reef regions, camera systems, depths, or underwater conditions.

## 2. Image Independence and Leakage

The dataset leakage audit found no exact duplicate image hashes across train, validation, and test splits. However, the audit does not exclude near-duplicate images, adjacent video frames, related image crops, or multiple images originating from the same coral colony. Independence at the colony or acquisition-session level remains unverified.

## 3. Prediction Ordering and Provenance

For E1, E2, and E3, test-image source paths and label order were directly compared with the original test split. For Stage1, Stage2, A1, and A2, prediction ordering is supported by source-code inspection and exact label-order matching rather than independent per-image path-array comparison. This difference in evidence strength should be disclosed.

## 4. Reproducibility

The environment package versions have been recorded. However, reproducibility metadata is incomplete for some experiments. Explicit random seeds, training histories, and dedicated metadata files are not available for every baseline and enhancement experiment. Exact reproduction of all training runs is therefore not guaranteed.

## 5. Threshold Selection and Model Selection

Classification thresholds were selected using validation data, and the reported test metrics were calculated using those selected thresholds. The thresholds should not be interpreted as independently optimized operational thresholds.

Multiple model configurations and threshold choices were explored. The recall endpoint used in the enhancement and training statistical comparisons was exploratory/post-hoc rather than preregistered. Findings should therefore be interpreted as exploratory evidence.

## 6. Statistical Assumptions

The paired permutation analyses rely on exchangeability of model assignments within matched observations under the null hypothesis. Bootstrap confidence intervals are pointwise 95% intervals and are not multiplicity-adjusted. Formal statistical significance should be based on the reported Holm-adjusted p-values, not on confidence intervals alone.

## 7. Class Definition and Label Scope

The primary task is binary classification of healthy hard coral and bleached hard coral. This does not represent the full range of coral health conditions, bleaching severity, disease, or recovery states. The external dataset experiment also used an unhealthy class whose semantic definition may differ from the NOAA bleached hard coral category.

## 8. Image Enhancement Limitations

CLAHE, LAB chromaticity correction, and Dark Channel Prior dehazing were evaluated as experimental image transformations. They are not physically calibrated underwater restoration methods. Their observed performance should not be generalized to all underwater imaging conditions.

## 9. Acquisition and Domain Bias Risks

Differences in illumination, water turbidity, depth, camera hardware, coral species, geographic location, and image acquisition procedures may affect model predictions. The current experiments do not isolate or quantify these potential sources of domain shift.

## 10. Operational Deployment Limitations

The reported classification metrics do not establish real-time inference capability, field reliability, robustness under changing underwater conditions, or suitability for autonomous reef-monitoring operations. These properties require separate system-level and field validation.

## 11. Recommended Future Validation

Future work should include:
- Geographically independent external test datasets.
- Colony-level or acquisition-session-level split validation.
- Near-duplicate and related-frame screening.
- Repeated training runs with documented random seeds.
- Complete training histories and experiment metadata.
- Evaluation across additional cameras, depths, lighting, and water conditions.
- Broader coral-health categories and severity assessment.
- Field testing and operational performance evaluation.

## 12. Overall Assessment

The current work provides a comparative evaluation on a held-out NOAA dataset with documented prediction arrays, threshold provenance, statistical comparisons, and exact duplicate checks. However, external generalization, colony-level independence, complete training reproducibility, and operational field reliability have not been established.

The results should be presented as experimental evidence for binary coral bleaching classification, not as proof of deployment-ready reef-monitoring performance.

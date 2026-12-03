# Coral Reef Health Assessment Using Deep Learning

## Comparative Experimental Results and Statistical Analysis

**Research project:** CoralClear AI
**Dataset:** NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset
**Report date:** 2026-11-17
**Classification task:** Healthy hard coral vs bleached hard coral

---

## 1. Experimental overview

This report consolidates the recorded results of seven experimental
configurations developed for binary coral health classification.

The experiments comprise:

- Stage 1 and Stage 2: baseline EfficientNetB0 training.
- A1 and A2: training ablation experiments.
- E1, E2 and E3: image-enhancement experiments.

The classification labels are:

- 0: Healthy hard coral.
- 1: Bleached hard coral.

The test set contains 1,565 images:

- Healthy: 974.
- Bleached: 591.

The input images were processed at 224 Ã— 224 pixels.

## 2. Experimental configurations

| Model | Experimental configuration |
|---|---|
| Stage 1 | Frozen EfficientNetB0 |
| Stage 2 | Partially fine-tuned EfficientNetB0 |
| A1 | Fine-tuning without augmentation |
| A2 | Frozen backbone without augmentation |
| E1 | CLAHE image enhancement |
| E2 | LAB colour correction |
| E3 | Dark Channel Prior dehazing |

## 3. Consolidated test performance

All metrics are expressed as percentages.

| Model | Experimental configuration | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | ROC-AUC (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 1 | Frozen EfficientNetB0 | 85.43 | 80.10 | 81.73 | 80.90 | 91.79 |
| Stage 2 | Partially fine-tuned EfficientNetB0 | 88.75 | 82.57 | 89.00 | 85.67 | 95.12 |
| A1 | Fine-tuning without augmentation | 89.46 | 87.11 | 84.60 | 85.84 | 94.86 |
| A2 | Frozen backbone without augmentation | 86.20 | 80.79 | 83.25 | 82.00 | 92.08 |
| E1 | CLAHE | 84.28 | 77.60 | 82.06 | 79.77 | 91.03 |
| E2 | LAB colour correction | 85.24 | 77.52 | 85.79 | 81.45 | 91.75 |
| E3 | Dark Channel Prior | 84.28 | 76.34 | 84.60 | 80.26 | 91.24 |

The highest observed accuracy was achieved by A1 (89.46%).
The highest observed recall and ROC-AUC were achieved by Stage 2
(89.00% and 95.12%, respectively).

A1 achieved the highest observed precision (87.11%) and F1-score
(85.84%). The differences between configurations must be interpreted
using the paired statistical tests reported below.

## 4. Training ablation analysis

### 4.1 Stage 2 compared with A1

Stage 2 achieved higher recall than A1, with an observed difference
of approximately 4.40 percentage points. The paired permutation
test found this difference statistically significant after Holm
correction.

A1 achieved higher precision than Stage 2, with an observed
difference of approximately 4.53 percentage points in favour of A1.
This difference was also significant after correction.

The accuracy, F1-score and ROC-AUC differences were not significant
under the specified corrected permutation tests.

This indicates a precision-recall trade-off between these
configurations rather than an unambiguous overall winner.

### 4.2 Stage 2 compared with A2

Stage 2 showed significantly higher accuracy, recall, F1-score
and ROC-AUC than A2 under the specified paired permutation tests.

The precision difference was not statistically significant.

### 4.3 A1 compared with A2

A1 showed significantly higher accuracy, precision, F1-score
and ROC-AUC than A2. The recall difference was not significant.

These results are consistent with a benefit from partial
fine-tuning in this particular no-augmentation comparison.
They do not establish a universal causal effect across datasets
or training conditions.

### 4.4 Paired permutation results

Differences are calculated as first model minus second model.
The p-values shown below include Holm correction.

| comparison | metric | difference_first_minus_second | p_raw | p_holm | significant_holm_0.05 |
| --- | --- | --- | --- | --- | --- |
| Stage 2 - A1 | accuracy | -0.007029 | 0.206736 | 0.413472 | False |
| Stage 2 - A1 | precision | -0.045334 | 0.000020 | 0.000240 | True |
| Stage 2 - A1 | recall | 0.043993 | 0.000020 | 0.000060 | True |
| Stage 2 - A1 | f1 | -0.001692 | 0.768265 | 0.768265 | False |
| Stage 2 - A1 | roc_auc | 0.002599 | 0.046859 | 0.187436 | False |
| Stage 2 - A2 | accuracy | 0.025559 | 0.000620 | 0.003100 | True |
| Stage 2 - A2 | precision | 0.017864 | 0.128897 | 0.386692 | False |
| Stage 2 - A2 | recall | 0.057530 | 0.000020 | 0.000060 | True |
| Stage 2 - A2 | f1 | 0.036678 | 0.000060 | 0.000360 | True |
| Stage 2 - A2 | roc_auc | 0.030313 | 0.000020 | 0.000240 | True |
| A1 - A2 | accuracy | 0.032588 | 0.000020 | 0.000240 | True |
| A1 - A2 | precision | 0.063198 | 0.000020 | 0.000240 | True |
| A1 - A2 | recall | 0.013536 | 0.289174 | 0.289174 | False |
| A1 - A2 | f1 | 0.038369 | 0.000020 | 0.000240 | True |
| A1 - A2 | roc_auc | 0.027714 | 0.000020 | 0.000240 | True |

### 4.5 Paired bootstrap confidence intervals

The following intervals are 95% pointwise paired bootstrap
percentile confidence intervals.

| comparison | metric | difference_first_minus_second | ci_2.5 | ci_97.5 |
| --- | --- | --- | --- | --- |
| Stage 2 - A1 | accuracy | -0.006991 | -0.016613 | 0.002556 |
| Stage 2 - A1 | precision | -0.045255 | -0.061755 | -0.029965 |
| Stage 2 - A1 | recall | 0.044030 | 0.028765 | 0.060914 |
| Stage 2 - A1 | f1 | -0.001606 | -0.014208 | 0.011043 |
| Stage 2 - A1 | roc_auc | 0.002611 | 0.000789 | 0.004524 |
| Stage 2 - A2 | accuracy | 0.025611 | 0.011502 | 0.039617 |
| Stage 2 - A2 | precision | 0.017892 | -0.005353 | 0.040612 |
| Stage 2 - A2 | recall | 0.057644 | 0.033841 | 0.081218 |
| Stage 2 - A2 | f1 | 0.036776 | 0.018428 | 0.054976 |
| Stage 2 - A2 | roc_auc | 0.030305 | 0.023100 | 0.037939 |
| A1 - A2 | accuracy | 0.032614 | 0.019808 | 0.045367 |
| A1 - A2 | precision | 0.063202 | 0.041669 | 0.085481 |
| A1 - A2 | recall | 0.013609 | -0.008460 | 0.035533 |
| A1 - A2 | f1 | 0.038407 | 0.022110 | 0.054898 |
| A1 - A2 | roc_auc | 0.027680 | 0.021203 | 0.034609 |

### 4.6 McNemar exact tests

| comparison | first_only_correct | second_only_correct | discordant_pairs | p_raw | p_holm | significant_holm_0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 2 - A1 | 26 | 37 | 63 | 0.207368 | 0.207368 | False |
| Stage 2 - A2 | 86 | 46 | 132 | 0.000631 | 0.001263 | True |
| A1 - A2 | 80 | 29 | 109 | 0.000001 | 0.000003 | True |

The Stage 2 versus A1 McNemar comparison was not significant.
Stage 2 versus A2 and A1 versus A2 were significant after
Holm correction.

## 5. Image-enhancement experiment analysis

The enhancement experiments evaluated:

- E1: CLAHE.
- E2: LAB colour correction.
- E3: Dark Channel Prior dehazing.

E2 achieved the highest observed accuracy, recall, F1-score and
ROC-AUC among the three enhancement configurations. E1 achieved
slightly higher observed precision.

The Stage 4.11 paired statistical analysis identified a
significant recall difference between E2 and E1:

- Recall advantage for E2: approximately 3.72 percentage points.
- Holm-adjusted permutation p-value: approximately 0.00990.

No pairwise accuracy comparison among E1, E2 and E3 was significant.
No McNemar comparison among these three enhancement configurations
was significant after correction.


### E1, E2 and E3 paired permutation tests

| comparison | metric | difference_first_minus_second | p_raw | p_holm |
| --- | --- | --- | --- | --- |
| E1_CLAHE vs E2_LAB | accuracy | -0.0096 | 0.2060 | 1.0000 |
| E1_CLAHE vs E2_LAB | precision | 0.0008 | 0.9467 | 1.0000 |
| E1_CLAHE vs E2_LAB | recall | -0.0372 | 0.0033 | 0.0099 |
| E1_CLAHE vs E2_LAB | f1 | -0.0168 | 0.0627 | 0.6892 |
| E1_CLAHE vs E2_LAB | roc_auc | -0.0072 | 0.0343 | 0.4114 |
| E1_CLAHE vs E3_DCP | accuracy | 0.0000 | 1.0000 | 1.0000 |
| E1_CLAHE vs E3_DCP | precision | 0.0126 | 0.2659 | 1.0000 |
| E1_CLAHE vs E3_DCP | recall | -0.0254 | 0.0784 | 0.1567 |
| E1_CLAHE vs E3_DCP | f1 | -0.0049 | 0.6441 | 1.0000 |
| E1_CLAHE vs E3_DCP | roc_auc | -0.0021 | 0.6081 | 1.0000 |
| E2_LAB vs E3_DCP | accuracy | 0.0096 | 0.2016 | 1.0000 |
| E2_LAB vs E3_DCP | precision | 0.0119 | 0.2603 | 1.0000 |
| E2_LAB vs E3_DCP | recall | 0.0118 | 0.3842 | 0.3842 |
| E2_LAB vs E3_DCP | f1 | 0.0119 | 0.1699 | 1.0000 |
| E2_LAB vs E3_DCP | roc_auc | 0.0051 | 0.1641 | 1.0000 |

### E1, E2 and E3 bootstrap confidence intervals

| comparison | metric | difference_first_minus_second | ci_2.5 | ci_97.5 |
| --- | --- | --- | --- | --- |
| E1_CLAHE vs E2_LAB | accuracy | -0.0096 | -0.0230 | 0.0045 |
| E1_CLAHE vs E2_LAB | precision | 0.0008 | -0.0194 | 0.0220 |
| E1_CLAHE vs E2_LAB | recall | -0.0372 | -0.0609 | -0.0135 |
| E1_CLAHE vs E2_LAB | f1 | -0.0168 | -0.0341 | 0.0007 |
| E1_CLAHE vs E2_LAB | roc_auc | -0.0072 | -0.0138 | -0.0004 |
| E1_CLAHE vs E3_DCP | accuracy | 0.0000 | -0.0147 | 0.0153 |
| E1_CLAHE vs E3_DCP | precision | 0.0126 | -0.0096 | 0.0350 |
| E1_CLAHE vs E3_DCP | recall | -0.0254 | -0.0508 | 0.0017 |
| E1_CLAHE vs E3_DCP | f1 | -0.0049 | -0.0240 | 0.0146 |
| E1_CLAHE vs E3_DCP | roc_auc | -0.0021 | -0.0099 | 0.0058 |
| E2_LAB vs E3_DCP | accuracy | 0.0096 | -0.0045 | 0.0236 |
| E2_LAB vs E3_DCP | precision | 0.0119 | -0.0086 | 0.0327 |
| E2_LAB vs E3_DCP | recall | 0.0118 | -0.0102 | 0.0355 |
| E2_LAB vs E3_DCP | f1 | 0.0119 | -0.0051 | 0.0292 |
| E2_LAB vs E3_DCP | roc_auc | 0.0051 | -0.0014 | 0.0116 |

### E1, E2 and E3 McNemar tests

| comparison | first_only_correct | second_only_correct | discordant_pairs | p_raw | p_holm |
| --- | --- | --- | --- | --- | --- |
| E1_CLAHE vs E2_LAB | 54 | 69 | 123 | 0.2066 | 0.6088 |
| E1_CLAHE vs E3_DCP | 74 | 74 | 148 | 1.0000 | 1.0000 |
| E2_LAB vs E3_DCP | 68 | 53 | 121 | 0.2029 | 0.6088 |


The primary recall analysis was designated after earlier results
had been examined. It should therefore be described as exploratory
or post-hoc, not as a preregistered confirmatory endpoint.

## 6. Interpretation of research figures

The following figures were generated:

- `Figure_1_Overall_Performance.png`
- `Figure_2_Performance_Heatmap.png`
- `Figure_3_ROC_AUC_Comparison.png`
- `Figure_4_Experiment_Family_Comparison.png`
- `Figure_5_Paired_Bootstrap_Comparisons.png`
- `Figure_6_McNemar_Discordant_Counts.png`

Figure 1 compares accuracy, precision, recall and F1-score.

Figure 2 provides a heatmap of all five evaluation metrics.

Figure 3 compares ROC-AUC values. It is a bar-chart comparison,
not a set of ROC curves.

Figure 4 shows descriptive mean performance by experiment family.
The family sizes differ, so these averages should not be treated
as controlled comparisons or inferential evidence.

Figure 5 visualizes paired bootstrap differences and confidence
intervals, with significance annotations derived from adjusted
permutation tests.

Figure 6 visualizes discordant correct-prediction counts used
in the McNemar comparisons.

## 7. Overall findings

The experiments demonstrate that training configuration and
image enhancement can produce different classification trade-offs.

Stage 2 is the strongest configuration for observed recall and
ROC-AUC. A1 achieves the strongest observed accuracy, precision
and F1-score.

The image-enhancement experiments did not outperform the strongest
baseline or training-ablation configurations on the recorded
test metrics. E2 nevertheless showed a recall improvement over
E1 in the paired exploratory analysis.

These results suggest that the training strategy had a stronger
observed influence on performance than the tested enhancement
methods in this experimental setup.

## 8. Limitations and threats to validity

1. The evaluation uses one held-out NOAA test split. Geographic,
   temporal and environmental independence of test images has not
   been established here.

2. Results do not demonstrate generalization to all coral species,
   reef regions, camera systems or underwater conditions.

3. Individual thresholds were selected using validation data.
   Performance comparisons therefore reflect each configuration
   at its selected operating threshold.

4. The primary recall endpoint in Stage 4.11 was selected
   post-hoc. The associated inference is exploratory.

5. Bootstrap intervals are pointwise and not multiplicity-adjusted.

6. Paired permutation tests rely on exchangeability assumptions
   under the null hypothesis.

7. Traditional image-enhancement methods used here are experimental
   transformations, not physically calibrated underwater restoration.

8. The external dataset experiment used an unhealthy class whose
   semantic definition is not necessarily identical to NOAA's
   bleached hard coral category.

9. The family-level averages are descriptive and based on unequal
   numbers of configurations.

10. Stage 1 metrics in the consolidated table were recorded at
    rounded precision. They should not be interpreted as
    higher-precision estimates.

## 9. Reproducibility

The analysis artifacts include:

- Consolidated test metrics in CSV and JSON format.
- Paired bootstrap confidence intervals.
- Paired permutation test results.
- Exact McNemar test results.
- Generated research figures.
- Experiment-specific prediction and probability arrays.

The analysis scripts and original experiment outputs should be
retained together with the report to support reproducibility.

## 10. Conclusion

The comparative experiments identify Stage 2 and A1 as the
strongest training configurations under different evaluation
priorities. Stage 2 provides higher bleaching recall, while A1
provides higher precision and the highest observed F1-score.

The tested image-enhancement transformations produced more modest
results. LAB correction showed a statistically significant
recall advantage over CLAHE in the exploratory paired analysis,
but the enhancement configurations did not demonstrate a
significant pairwise accuracy advantage.

Further validation on geographically independent coral imagery,
additional acquisition conditions and larger external datasets
is required before making claims about operational reef-monitoring
generalization.

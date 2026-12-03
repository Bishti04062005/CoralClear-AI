# CoralClear AI
## Research Limitations and Reproducibility

### 1. Experimental Overview

CoralClear AI is a binary coral health classification system developed using an EfficientNetB0-based deep learning architecture.

The classification task distinguishes between:

- Class 0: Healthy hard coral (`CORAL`)
- Class 1: Bleached hard coral (`CORAL_BL`)

The model receives RGB images resized to 224 × 224 pixels and produces a sigmoid probability representing the likelihood of the bleached class.

Seven model configurations were evaluated:

1. Stage 1 – Initial transfer-learning model
2. Stage 2 – Partial fine-tuning
3. A1 – Partial fine-tuning without data augmentation
4. A2 – Frozen backbone without data augmentation
5. E1 – CLAHE preprocessing
6. E2 – LAB chromaticity correction
7. E3 – Dark Channel Prior preprocessing

All seven configurations were evaluated using their existing checkpoints and corresponding inference pipelines.

### 2. Dataset Description

#### 2.1 Original NOAA Dataset

The original dataset was obtained from:

`NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset`

The dataset contained 10,419 images.

| Split | Images |
|---|---:|
| Training | 7,292 |
| Validation | 1,562 |
| Testing | 1,565 |
| Total | 10,419 |

The binary classification labels were derived from the dataset image paths:

- `CORAL`: Healthy hard coral
- `CORAL_BL`: Bleached hard coral

#### 2.2 External Evaluation Dataset

The additional evaluation dataset was obtained from:

https://huggingface.co/datasets/esahit/coral-health-classification

The dataset card reports 1,599 images across three categories. The dead-coral category was excluded from the binary evaluation.

The resulting binary evaluation set contained 1,169 images.

| Class | Images |
|---|---:|
| Healthy | 661 |
| Bleached | 508 |
| Total | 1,169 |

The dataset card describes two source groups as BU and BHD. However, filenames use HBD for the second group. This discrepancy was retained and documented rather than silently corrected.

The source-wise distribution used in the analysis was:

| Source | Images |
|---|---:|
| BU | 258 |
| HBD | 911 |
| Total | 1,169 |

The external labels are dataset-provided labels. They were not independently verified by marine scientists as part of this experiment.

The dataset card declares a CC license, but the exact Creative Commons version and applicable terms were not independently verified. Therefore, license verification remains pending.

### 3. Dataset Provenance and Duplicate Audit

A duplicate and image-similarity audit was conducted between the original NOAA dataset and the external evaluation images.

The audit included:

- SHA256 cryptographic hash comparison.
- Perceptual hash (pHash) comparison.
- Nearest-neighbour perceptual distance analysis.

Audit summary:

| Audit | Result |
|---|---:|
| NOAA images hashed | 10,419 |
| External images hashed | 1,169 |
| Exact SHA256 matches | 0 |
| pHash candidates at distance ≤ 8 | 0 |
| Minimum nearest pHash distance | 10 |
| Mean nearest pHash distance | 15.5945 |
| Median nearest pHash distance | 16 |

These findings indicate that no exact image matches or pHash candidates within the selected threshold were detected.

However, the audit does not establish independence at the coral-colony, collection-site, or biological-source level. It also cannot rule out all forms of visual similarity or shared provenance.

The audit should therefore be interpreted as an image-level duplicate screening procedure rather than proof of complete dataset independence.

### 4. Model Architecture and Training Methodology

#### 4.1 Common Architecture

The primary architecture was EfficientNetB0 initialized with ImageNet-pretrained weights.

The documented baseline architecture includes:

- Input dimensions: 224 × 224 × 3.
- EfficientNetB0 convolutional backbone.
- Global Average Pooling.
- Dropout with a rate of 0.30.
- Dense output layer with one sigmoid-activated unit.
- Binary cross-entropy loss.

The input images were represented as RGB images with pixel values in the 0–255 range in the original training pipeline.

#### 4.2 Stage 1: Initial Transfer Learning

The Stage 1 model was initialized using ImageNet-pretrained EfficientNetB0 weights.

The original model-building script documents:

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNetB0 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss | Binary cross-entropy |
| Dropout | 0.30 |
| Data augmentation | Enabled |
| Early stopping | Validation loss, patience 3 |
| Checkpoint selection | Lowest validation loss |

The documented augmentation operations were:

- Random horizontal flipping.
- Random rotation with factor 0.05.
- Random zoom with factor 0.10.
- Random contrast with factor 0.10.

The EfficientNetB0 backbone was frozen during this initial training stage.

Class weights were calculated dynamically from the training-set class distribution.

#### 4.3 Stage 2: Partial Fine-Tuning

Stage 2 was initialized from the trained Stage 1 checkpoint.

The original fine-tuning script documents:

| Parameter | Configuration |
|---|---|
| Initialization | Stage 1 checkpoint |
| Architecture | EfficientNetB0 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Initial learning rate | 0.00001 |
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Frozen backbone layers | First 100 |
| Remaining backbone layers | Trainable, except Batch Normalization |
| Data augmentation | Retained from Stage 1 model |
| Early stopping | Validation loss, patience 3 |
| Learning-rate reduction | Factor 0.5, patience 2 |
| Minimum learning rate | 0.0000001 |

Batch Normalization layers were kept frozen during fine-tuning.

Class weights were calculated dynamically from the training-set class distribution.

#### 4.4 A1: Partial Fine-Tuning Without Data Augmentation

A1 was designed to investigate the effect of removing data augmentation while retaining partial fine-tuning.

The experiment was initialized from the trained Stage 1 model.

| Parameter | Configuration |
|---|---|
| Initialization | Trained Stage 1 checkpoint |
| Architecture | EfficientNetB0 |
| Random seed | 42 |
| Input size | 224 × 224 |
| Batch size | 32 |
| Requested epochs | 10 |
| Completed epochs | 10 |
| Learning rate | 0.00001 |
| Dropout | 0.30 |
| Augmentation | Disabled |
| Frozen backbone layers | First 100 |
| Remaining backbone layers | Trainable, according to the original training implementation |
| Class weights | Healthy: 0.8029; Bleached: 1.3250 |
| Threshold selection | Maximum validation F1 |
| Selected threshold | 0.58 |

The original A1 training script documents early stopping based on validation loss, with patience 3 and restoration of the best weights.

The saved A1 metadata reports:

- Training images: 7,292.
- Validation images: 1,562.
- Test images: 1,565.

#### 4.5 A2: Frozen Backbone Without Data Augmentation

A2 was designed to compare partial fine-tuning with a fully frozen EfficientNetB0 backbone.

The experiment was initialized from the Stage 1 checkpoint.

| Parameter | Configuration |
|---|---|
| Initialization | Stage 1 checkpoint |
| Architecture | EfficientNetB0 |
| Random seed | 42 |
| Input size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Completed epochs | 10 |
| Learning rate | 0.001 |
| Dropout | 0.30 |
| Backbone | Fully frozen |
| Augmentation | Disabled |
| Class weights | Healthy: 0.8029; Bleached: 1.3250 |
| Threshold selection | Maximum validation F1 |
| Selected threshold | 0.51 |

The original A2 training script documents early stopping based on validation loss and a best-validation-loss checkpoint.

#### 4.6 E1: CLAHE Preprocessing

E1 investigated Contrast Limited Adaptive Histogram Equalization (CLAHE) as an image preprocessing approach.

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNetB0 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Binary cross-entropy |
| Dropout | 0.30 |
| Data augmentation | Enabled |
| CLAHE clip limit | 2.0 |
| CLAHE tile grid | 8 × 8 |
| Best epoch | 7 |

The recorded best validation loss was 0.388903.

#### 4.7 E2: LAB Chromaticity Correction

E2 investigated partial LAB chromaticity correction as an image preprocessing approach.

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNetB0 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Binary cross-entropy |
| Dropout | 0.30 |
| Data augmentation | Enabled |
| Correction strength | 0.15 |
| Best epoch | 10 |

The recorded best validation loss was 0.378173.

#### 4.8 E3: Dark Channel Prior Preprocessing

E3 investigated Dark Channel Prior (DCP)-based preprocessing.

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNetB0 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Binary cross-entropy |
| Dropout | 0.30 |
| Data augmentation | Enabled |
| DCP patch size | 15 |
| Omega | 0.75 |
| Minimum transmission | 0.25 |
| Best epoch | 10 |

The recorded best validation loss was 0.388112.

The E1, E2 and E3 training metadata record the same class weights:

- Healthy: 0.8029068487
- Bleached: 1.3253362414

### 5. Model Evaluation Protocol

All seven model configurations were evaluated using their existing model checkpoints, preprocessing pipelines, and predetermined classification thresholds.

The thresholds were:

| Model | Threshold |
|---|---:|
| Stage 1 | 0.45 |
| Stage 2 | 0.35 |
| A1 | 0.58 |
| A2 | 0.51 |
| E1 – CLAHE | 0.47 |
| E2 – LAB | 0.45 |
| E3 – DCP | 0.39 |

A prediction probability greater than or equal to the selected threshold was classified as bleached.

No external validation images were used for model training or threshold optimization.

The external evaluation used the existing inference implementation and saved per-image predictions for all seven models.

Performance was evaluated using:

- Accuracy.
- Precision.
- Recall (Sensitivity).
- Specificity.
- F1-score.
- ROC-AUC.
- Confusion matrix values.

### 6. Statistical Analysis

Stratified bootstrap analysis was conducted using:

- 2,000 resamples.
- Random seed: 42.
- 95% percentile confidence intervals.
- Separate resampling of healthy and bleached image groups.

Paired bootstrap analysis compared A1 against the other six models using the same sampled image indices for both models.

The paired comparison metrics were:

- Accuracy.
- F1-score.
- ROC-AUC.

The paired confidence intervals were calculated from image-level paired differences.

The external paired bootstrap results are exploratory comparisons. Their individual confidence intervals were not adjusted for multiple comparisons and should not be interpreted as multiplicity-adjusted formal hypothesis tests.

A separate original NOAA test-set statistical comparison used permutation tests and Holm adjustment. These results are distinct from the external-validation paired bootstrap analysis.

The statistical procedures should be interpreted in light of the available image-level data and the absence of verified colony-level or site-level grouping information.

### 7. Original NOAA Test-Set Results

The original NOAA test set contained 1,565 images.

The observed results were:

| Model | Threshold | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Stage 1 | 0.45 | 85.43% | 80.90% | 91.79% |
| Stage 2 | 0.35 | 88.75% | 85.67% | 95.12% |
| A1 | 0.58 | 89.46% | 85.84% | 94.86% |
| A2 | 0.51 | 86.20% | 82.00% | 92.08% |
| E1 – CLAHE | 0.47 | 84.28% | 79.77% | 91.03% |
| E2 – LAB | 0.45 | 85.24% | 81.45% | 91.75% |
| E3 – DCP | 0.39 | 84.28% | 80.26% | 91.24% |

A1 achieved the highest observed accuracy and F1-score, while Stage 2 achieved the highest ROC-AUC.

These results describe performance on the original test set and should not be interpreted as external generalization performance.

### 8. External Evaluation Results

The external binary evaluation set contained 1,169 images.

The observed results were:

| Model | Accuracy | Precision | Recall | Specificity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 | 63.47% | 54.90% | 89.37% | 43.57% | 68.02% | 82.48% |
| Stage 2 | 74.42% | 67.27% | 80.12% | 70.05% | 73.14% | 83.39% |
| A1 | 79.30% | 77.03% | 74.61% | 82.90% | 75.80% | 85.94% |
| A2 | 65.36% | 56.26% | 91.14% | 45.54% | 69.57% | 84.43% |
| E1 – CLAHE | 70.23% | 61.90% | 81.89% | 61.27% | 70.51% | 79.62% |
| E2 – LAB | 57.31% | 50.50% | 89.76% | 32.38% | 64.64% | 79.09% |
| E3 – DCP | 54.15% | 48.57% | 93.31% | 24.05% | 63.88% | 79.97% |

A1 achieved the highest observed external accuracy, precision, F1-score, and ROC-AUC among the evaluated configurations.

Stage 2 achieved higher external recall than A1, while E3 achieved the highest recall and the lowest specificity.

The external results indicate that performance differed from the original NOAA test-set results. This difference should be interpreted as evidence of a generalization challenge on the additional combined dataset, rather than proof of performance across all coral monitoring environments.

### 9. Research Limitations

#### 9.1 External Annotation Reliability

The external dataset labels were obtained from dataset-provided annotations and filenames. Independent expert verification was not performed in this study.

Consequently, annotation errors and inconsistencies may affect the reported metrics.

#### 9.2 Dataset Provenance

The external dataset combines images from multiple source datasets. Complete image-level collection histories and biological provenance were not established for every image.

The filename discrepancy between HBD and the dataset card's BHD terminology is also a documentation limitation.

#### 9.3 Dataset Imbalance

The external binary dataset contains 661 healthy images and 508 bleached images.

Additionally, the source distribution is uneven:

| Source | Images |
|---|---:|
| BU | 258 |
| HBD | 911 |

The larger HBD subset contributes more heavily to the overall evaluation results.

#### 9.4 Domain Shift

The evaluated models demonstrated lower performance on the external dataset than on the original NOAA test set.

This indicates that model performance may be affected by differences between datasets, including image characteristics, collection conditions, and annotation practices.

The specific contribution of each factor was not isolated in this experiment.

#### 9.5 Biological Independence

The image-level duplicate audit does not establish that images represent independent coral colonies or collection sites.

The bootstrap procedure resampled images rather than colonies or collection sites because the required grouping metadata was not available.

Therefore, the reported confidence intervals may not fully represent uncertainty arising from biological or collection-level clustering.

#### 9.6 Threshold Dependence

The classification metrics depend on model-specific thresholds established before external evaluation.

Although this preserves the original evaluation protocol, the reported threshold-based metrics do not represent performance after external threshold optimization.

#### 9.7 Generalization

The external evaluation provides evidence of performance on an additional combined dataset. It does not establish generalization to all coral species, geographical regions, underwater imaging conditions, or real-world monitoring environments.

#### 9.8 Training-History Availability

The original training scripts, model checkpoints, and several experiment metadata files were available for inspection.

However, complete epoch-by-epoch training histories were not located for Stage 1, Stage 2, and A1 during the manuscript audit.

The A2, E1, E2, and E3 training-history records were available.

Consequently, complete learning curves and epoch-level training dynamics cannot currently be reconstructed for every configuration from the located artifacts.

The missing histories should not be replaced with estimated or reconstructed values.

#### 9.9 Training Environment Provenance

The software versions recorded in this document describe the environment inspected during the reproducibility audit. They do not independently establish that every original model checkpoint was trained using the same software versions.

The original training hardware and exact historical software environment remain incompletely documented.

### 10. Reproducibility and Software Environment

The following software environment was inspected during the final reproducibility audit:

| Component | Recorded version |
|---|---|
| Python | 3.11.9 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| NumPy | 2.4.6 |
| Pandas | 3.0.6 |
| Scikit-learn | 1.9.1 |
| Pillow | 12.3.0 |
| OpenCV | 5.0.0 |
| Operating system | Windows 10, build 26200 |
| GPU devices detected | None |

These are the versions observed in the inspected environment, not confirmed historical training-environment versions.

TensorFlow reported no GPU devices in the inspected environment. Original training hardware availability was not independently established.

#### 10.1 Model Checkpoint Integrity

SHA256 hashes were calculated for the seven model checkpoints.

| Model | Checkpoint SHA256 |
|---|---|
| Stage 1 | `427F26AA28DF18DD4B49FAAB40B96C2A20AE1452F847417B4115FD31B1B46D05` |
| Stage 2 | `DB658B30DA8C3486481D669BE71E5807C52873596DBD1F1463DC3A078F83DA71` |
| A1 | `3DA7E0BBDE955058AD966CB3DFF8C82FD4C47C44C90CDC94E27C503BEAE812F1` |
| A2 | `D7910A8417FC4B4DD13A43CD7DA9F0A4CBE3DE901342263F370B2951B5E375C0` |
| E1 – CLAHE | `5FEBDD1EEF3319D9F759DDE1448AA7368BA370D6B5C636C7B426B5EEC2CF1051` |
| E2 – LAB | `F50765E0BF53A1F1D35E550FA1F273387C54904DCA9E709F258647AF7CA6A14D` |
| E3 – DCP | `B9E86EBEF572300985ACB3054BE49FBEF09BA619A875DCAEC2CCC0CC94685614` |

These hashes identify the exact checkpoint files inspected during the audit and can be used to verify file integrity.

#### 10.2 Reproducibility Artifacts

Important project artifacts include:

| Artifact | Purpose |
|---|---|
| `ml/src/train.py` | Stage 1 training |
| `ml/src/build_model.py` | EfficientNetB0 architecture |
| `ml/src/data_pipeline.py` | Original dataset loading and preprocessing |
| `ml/src/fine_tune.py` | Stage 2 fine-tuning |
| `ml/src/stage4_6_ablation_no_augmentation.py` | A1 training |
| `ml/src/stage4_6_ablation_frozen_no_augmentation.py` | A2 training |
| `ml/app/inference.py` | Model loading and inference preprocessing |
| `ml/app/app.py` | Streamlit application |
| `external_evaluation.py` | External dataset evaluation |
| `bootstrap_analysis.py` | Bootstrap confidence intervals |
| `paired_bootstrap_analysis.py` | Paired model comparisons |
| `create_research_tables.py` | Research workbook generation |
| `create_research_figures.py` | Research figure generation |

Important external evaluation result files:

- `external_overall_metrics.csv`
- `external_source_metrics.csv`
- `external_per_image_predictions.csv`
- `external_bootstrap_confidence_intervals.csv`
- `paired_bootstrap_A1_comparisons.csv`

Research figures are stored in:

`ml/external_validation/figures/`

The consolidated research workbook is stored in:

`ml/external_validation/CoralClear_AI_Research_Results.xlsx`

### 11. Reproducibility Information Requiring Further Verification

The following details remain incomplete or require additional historical evidence before journal submission:

- Exact original Stage 1, Stage 2, and A1 epoch-level training histories.
- Exact historical Python, TensorFlow, Keras, and dependency versions used to create each checkpoint.
- Original training hardware and GPU configuration.
- Original training execution dates and complete environment lockfiles.
- Exact dataset snapshot identifiers and download dates for every experiment.
- Independent verification of external dataset labels.
- Verification of the external dataset's precise license terms.
- Colony-level and collection-site-level provenance.

Where these records are unavailable, the manuscript should explicitly state the limitation rather than infer or fabricate missing information.

### 12. Conclusion

The experiments provide a comparative evaluation of seven EfficientNetB0-based coral health classification configurations.

A1 achieved the highest observed accuracy and F1-score on both the original NOAA test set and the external combined dataset. Stage 2 achieved the highest ROC-AUC on the original test set and higher recall than A1 on the external dataset.

The external evaluation, source-wise analysis, bootstrap confidence intervals, and paired comparisons provide additional evidence for the observed performance differences.

Nevertheless, independent expert annotation, improved biological provenance, geographically diverse field validation, and complete historical training records remain important requirements for establishing broader real-world applicability and improving reproducibility.

### 8.1 Training Configuration

All seven configurations were developed using the EfficientNetB0 architecture with ImageNet-pretrained weights. The input images were processed as RGB images with a resolution of 224 × 224 pixels.

**Stage 1 — Initial Transfer Learning**

The initial model used a frozen EfficientNetB0 backbone with a global average pooling layer, dropout (0.30), and a sigmoid output layer. Data augmentation consisted of horizontal flipping, random rotation (0.05), random zoom (0.10), and random contrast (0.10).

Training used the Adam optimizer with an initial learning rate of 0.001, binary cross-entropy loss, a batch size of 32, and a maximum of 10 epochs. Class weights were calculated from the training-set class frequencies. Early stopping monitored validation loss with a patience of three epochs, and the checkpoint with the lowest validation loss was retained.

**Stage 2 — Partial Fine-Tuning**

Stage 2 was initialized from the Stage 1 checkpoint. The first 100 EfficientNetB0 layers were frozen, while eligible upper layers were made trainable. Batch normalization layers remained frozen. Training used Adam with an initial learning rate of 0.00001, binary cross-entropy loss, a batch size of 32, and a maximum of 10 epochs. Early stopping, model checkpointing, and learning-rate reduction on validation-loss plateau were used.

**A1 — Partial Fine-Tuning Without Data Augmentation**

A1 was initialized from the Stage 1 checkpoint. The first 100 EfficientNetB0 layers were frozen, and the remaining eligible layers were fine-tuned. Data augmentation was disabled. Training used Adam with a learning rate of 0.00001, dropout of 0.30, a batch size of 32, and 10 epochs. The random seed was set to 42. Class weights were applied during training.

**A2 — Frozen Backbone Without Data Augmentation**

A2 was initialized from Stage 1, with the entire EfficientNetB0 backbone frozen and data augmentation disabled. Training used Adam with an initial learning rate of 0.001, dropout of 0.30, a batch size of 32, and a maximum of 10 epochs. The random seed was set to 42, and class weights were applied.

**E1 — CLAHE Preprocessing**

E1 used Contrast Limited Adaptive Histogram Equalization (CLAHE) as an image preprocessing method. The recorded parameters were a clip limit of 2.0 and an 8 × 8 tile grid.

**E2 — LAB Chromaticity Correction**

E2 applied partial chromaticity correction in the LAB color space, with a recorded correction strength of 0.15.

**E3 — Dark Channel Prior Preprocessing**

E3 used Dark Channel Prior-based preprocessing with a patch size of 15, an omega value of 0.75, and a minimum transmission value of 0.25.

For E1, E2, and E3, the available training metadata records EfficientNetB0 with ImageNet initialization, 224 × 224 input images, batch size 32, a maximum of 10 epochs, Adam optimization, an initial learning rate of 0.001, binary cross-entropy loss, class weighting, and the recorded augmentation operations. Their respective preprocessing methods were applied as documented in their experiment metadata.

**Reproducibility Note**

The configurations above reflect the inspected training scripts and metadata. A random seed was explicitly recorded for A1 and A2, but was not identified in the inspected Stage 1 training scripts. The original training environment's complete software versions and hardware specifications were not established. The software versions reported elsewhere in this document describe the subsequently inspected environment and should not be assumed to represent the original training environment.
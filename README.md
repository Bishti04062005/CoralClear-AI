# 🪸 CoralClear AI – AI-Powered Coral Reef Health Assessment

**🌐 Live Demo:** [Launch CoralClear AI](https://coralclear-ai-2026.streamlit.app/)

Explore the deployed application for AI-powered coral health classification using seven EfficientNetB0 model configurations.

**Features:**
- Healthy vs. Bleached Coral Classification
- Seven-model comparison
- Image enhancement experiments (CLAHE, LAB, DCP)
- Research performance dashboard
- Private model checkpoint integration using Hugging Face

CoralClear AI is a research-oriented deep-learning application for assessing coral reef health from underwater images. It investigates EfficientNetB0-based classification, image enhancement experiments, statistical evaluation, and external validation.

The application classifies images into two categories:

- **CORAL:** Healthy coral
- **CORAL_BL:** Bleached coral

## Features

- Upload coral images for prediction.
- Run an individual model or compare all seven models.
- View bleaching probabilities and model-specific decision thresholds.
- Explore research performance metrics and evaluation figures.
- Review model configurations and experimental results.

## Model Configurations

| Model | Description |
|---|---|
| Stage 1 | EfficientNetB0 baseline |
| Stage 2 | EfficientNetB0 fine-tuned |
| A1 | No augmentation |
| A2 | Frozen, no augmentation |
| E1 | CLAHE enhancement |
| E2 | LAB enhancement |
| E3 | Dark Channel Prior enhancement |

All models use 224 × 224 RGB image inputs.

## Repository Structure

```text
Coral_Reef_AI/
├── ml/
│   ├── app/
│   │   ├── app.py
│   │   ├── inference.py
│   │   └── data/
│   │       └── external_overall_metrics.csv
│   ├── models/
│   │   └── class_names.json
│   ├── experiments/
│   ├── src/
│   └── requirements.txt
├── bootstrap_analysis.py
├── create_external_manifest.py
├── create_research_figures.py
├── create_research_tables.py
├── external_evaluation.py
├── paired_bootstrap_analysis.py
├── phash_audit.py
├── requirements.txt
├── RESEARCH_LIMITATIONS_AND_REPRODUCIBILITY.md
├── README.md
└── .gitignore
```

Large datasets, local caches, trained model checkpoints, and selected local experiment artifacts are excluded from the public Git repository.

## Model Checkpoint Storage

The seven trained `.keras` checkpoints are intended to be stored in a separate private Hugging Face model repository.

The application supports:

1. Loading a checkpoint from `ml/models/` when available locally.
2. Downloading a checkpoint from the private Hugging Face repository when it is not available locally.

The private repository is:

`Ahana04062005/CoralClear-AI-Private-Models`

The application requires a Hugging Face read-access token configured as `HF_TOKEN` in the deployment environment. Never commit access tokens or credentials to GitHub.

**Note:** Model checkpoint hosting and public inference are subject to applicable dataset, model, and source-content permissions.

## Run Locally

Use Python 3.11.

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
python -m streamlit run ml/app/app.py
```

Local execution uses the model checkpoints present in `ml/models/`.

## Streamlit Community Cloud Deployment

Deployment configuration:

- Repository: `Bishti04062005/CoralClear-AI`
- Main file: `ml/app/app.py`
- Dependency file: `requirements.txt`
- Python version: 3.11

Configure the following secret in the Streamlit application settings:

```toml
HF_TOKEN = "your_hugging_face_read_token"
```

The token must have read access to the private model repository. Do not place it in source code, README files, or Git commits.

## Research Note

Predictions are model outputs and should not be interpreted as definitive ecological diagnoses.

Performance metrics describe the evaluated datasets and experimental setup. Results may vary with image quality, underwater lighting, coral species, and data sources.

External validation labels, dataset provenance, and redistribution permissions should be interpreted according to their documented verification status.

## External Validation

The seven trained models were evaluated on a separate external dataset containing 1,169 images: 661 healthy and 508 bleached.

External validation metrics are presented separately in the Streamlit Research Dashboard and are not combined with the original held-out research test-set results.

These results provide an additional assessment of model generalization and should be interpreted in light of the external dataset's provenance and documented limitations.

## Disclaimer

This project is intended for academic research and educational demonstration. It is not a substitute for expert marine ecological assessment.

## Data Attribution and Acknowledgements

This project uses coral bleaching and benthic imagery data provided by the Coral Reef Ecosystem Program (ESD), Pacific Islands Fisheries Science Center (PIFSC), National Marine Fisheries Service (NMFS), National Oceanic and Atmospheric Administration (NOAA), with funding support from the NOAA Coral Reef Conservation Program (CRCP).

CoralClear AI is an independent research project developed by Ahana Samanta and Pragya Mishra Prashasti. The analysis, model development, predictions, and interpretations presented in this project are solely those of the authors and do not represent or imply endorsement by, or affiliation with, NOAA.

### Dataset Citation

Ecosystem Sciences Division; Pacific Islands Fisheries Science Center (2022). *Benthic Cover Derived from Analysis of Benthic Images Collected in the Hawaiian Archipelago During the 2019 Bleaching Event.* NOAA's National Center for Environmental Information.

https://www.fisheries.noaa.gov/inport/item/59195

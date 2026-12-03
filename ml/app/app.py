
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import MODEL_CONFIG, predict_one, predict_all


# --------------------------------------------------
# PATHS
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
ML_DIR = APP_DIR.parent
PROJECT_DIR = ML_DIR.parent

REPORT_DIR = (
    ML_DIR
    / "experiments"
    / "Stage4_13_Research_Reporting"
)

FIGURES_DIR = REPORT_DIR / "figures"

MANUSCRIPT_FIGURES_DIR = (
    ML_DIR
    / "experiments"
    / "Stage4_14_Manuscript_Validation"
    / "figures"
)

RESULTS_CSV = REPORT_DIR / "consolidated_test_results.csv"

EXTERNAL_RESULTS_CSV = (
    APP_DIR / "data" / "external_overall_metrics.csv"
)

ROC_FIGURE = MANUSCRIPT_FIGURES_DIR / "Figure_7_Actual_ROC_Curves.png"
CM_FIGURE = MANUSCRIPT_FIGURES_DIR / "Figure_8_Confusion_Matrices.png"

MODEL_DETAILS = {
    "Stage 1": "Frozen EfficientNetB0 baseline",
    "Stage 2": "Partially fine-tuned EfficientNetB0",
    "A1": "Fine-tuning without augmentation",
    "A2": "Frozen backbone without augmentation",
    "E1 - CLAHE": "Contrast Limited Adaptive Histogram Equalization",
    "E2 - LAB": "LAB colour correction",
    "E3 - DCP": "Dark Channel Prior",
}

RESULT_NAME_MAP = {
    "E1": "E1 - CLAHE",
    "E2": "E2 - LAB",
    "E3": "E3 - DCP",
}


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CoralClear AI",
    page_icon="🪸",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main {
        background-color: #f7fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 2rem;
        border-radius: 16px;
        background: linear-gradient(
            120deg,
            #063b46,
            #087e8b
        );
        color: white;
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        color: white;
        font-size: 2.6rem;
    }

    .hero p {
        color: #e0f2f1;
        font-size: 1.05rem;
    }

    .section-heading {
        color: #075766;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_research_results():
    if not RESULTS_CSV.exists():
        return None

    data = pd.read_csv(RESULTS_CSV)

    data["display_name"] = data["model"].replace(
        RESULT_NAME_MAP
    )

    return data

@st.cache_data
def load_external_results():
    if not EXTERNAL_RESULTS_CSV.exists():
        return None

    data = pd.read_csv(EXTERNAL_RESULTS_CSV)

    data["display_name"] = data["model"].replace(
        RESULT_NAME_MAP
    )

    return data


research_data = load_research_results()
external_data = load_external_results()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🪸 CoralClear AI")
st.sidebar.caption("Coral Reef Health Assessment")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Prediction",
        "Research Dashboard",
        "About Models",
    ],
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Research scope**

    - Healthy hard coral
    - Bleached hard coral

    **Classification**

    - Class 0: CORAL
    - Class 1: CORAL_BL
    """
)


# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.markdown(
        """
        <div class="hero">
            <h1>🪸 CoralClear AI</h1>
            <p>
            AI-powered coral reef health assessment
            using EfficientNetB0 and image enhancement
            experiments.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Project Overview")

    st.write(
        """
        CoralClear AI is a deep-learning research system
        designed to classify underwater coral images into
        two categories:

        - **Healthy CORAL:** Healthy hard coral.
        - **Bleached CORAL:** Bleached hard coral.

        The system evaluates seven trained EfficientNetB0
        model configurations, including baseline,
        training ablation and image enhancement experiments.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models", "7")
    col2.metric("Image Input", "224 × 224")
    col3.metric("Classes", "2")

    st.divider()

    st.subheader("How the system works")

    st.markdown(
        """
        1. Upload an underwater coral image.
        2. Select one model or compare all seven models.
        3. The image is processed using the selected model's
           original preprocessing pipeline.
        4. The model estimates bleaching probability.
        5. A fixed validation-selected threshold determines
           the classification.
        """
    )

    st.info(
        "Start with Prediction to classify an uploaded image."
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

elif page == "Prediction":

    st.title("Coral Health Prediction")

    st.write(
        "Upload a coral image and select the model "
        "configuration for inference."
    )

    uploaded_file = st.file_uploader(
        "Upload coral image",
        type=["jpg", "jpeg", "png"],
    )

    mode = st.radio(
        "Prediction mode",
        [
            "Single Model",
            "Compare All Seven Models",
        ],
        horizontal=True,
    )

    selected_model = None

    if mode == "Single Model":

        selected_model = st.selectbox(
            "Select model",
            list(MODEL_CONFIG.keys()),
        )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Uploaded Image")
            st.image(
                image_bytes,
                caption=uploaded_file.name,
                use_container_width=True,
            )

        with col2:

            st.subheader("Classification")

            if st.button(
                "Run Prediction",
                type="primary",
                use_container_width=True,
            ):

                try:

                    with st.spinner(
                        "Running model inference..."
                    ):

                        if mode == "Single Model":

                            result = predict_one(
                                image_bytes,
                                selected_model,
                            )

                            results = [result]

                        else:

                            results = predict_all(
                                image_bytes
                            )

                    st.session_state[
                        "prediction_results"
                    ] = results

                    st.session_state[
                        "prediction_filename"
                    ] = uploaded_file.name

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

        results = st.session_state.get(
            "prediction_results"
        )

        if results:

            st.divider()

            st.subheader("Prediction Results")

            for result in results:

                with st.container(border=True):

                    st.markdown(
                        f"### {result['model']}"
                    )

                    probability = (
                        result["bleaching_probability"]
                    )

                    threshold = result["threshold"]

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Bleaching Probability",
                        f"{probability * 100:.2f}%",
                    )

                    col2.metric(
                        "Healthy Probability",
                        f"{result['healthy_probability'] * 100:.2f}%",
                    )

                    col3.metric(
                        "Decision Threshold",
                        f"{threshold:.2f}",
                    )

                    st.progress(
                        min(max(probability, 0.0), 1.0)
                    )

                    if result["class_id"] == 1:

                        st.error(
                            "Prediction: Bleached CORAL"
                        )

                    else:

                        st.success(
                            "Prediction: Healthy CORAL"
                        )

                    st.caption(
                        "Classification rule: "
                        "Bleached when probability >= "
                        f"{threshold:.2f}."
                    )

            if len(results) > 1:

                comparison = pd.DataFrame(results)

                st.subheader(
                    "Seven-Model Comparison"
                )

                comparison["Bleaching Probability (%)"] = (
                    comparison[
                        "bleaching_probability"
                    ] * 100
                )

                comparison["Threshold (%)"] = (
                    comparison["threshold"] * 100
                )

                st.dataframe(
                    comparison[
                        [
                            "model",
                            "Bleaching Probability (%)",
                            "Threshold (%)",
                            "decision",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

    else:

        st.info(
            "Upload a JPG, JPEG or PNG image to begin."
        )

    st.caption(
        "Predictions are model outputs for the uploaded "
        "image. They are not estimates of population-level "
        "coral reef health or test-set performance."
    )


# --------------------------------------------------
# RESEARCH DASHBOARD
# --------------------------------------------------

elif page == "Research Dashboard":

    st.title("Research Performance Dashboard")

    st.write(
        """
        Comparison of the seven trained models using
        the held-out research test set.
        """
    )

    st.warning(
        "These metrics describe the evaluated research "
        "test set. They are not predictions for an uploaded "
        "image and must not be interpreted as live model "
        "performance."
    )

    if research_data is None:

        st.error(
            "Research results CSV was not found."
        )

    else:

        data = research_data.copy()

        best_accuracy = data.loc[
            data["accuracy_percent"].idxmax()
        ]

        best_recall = data.loc[
            data["recall_percent"].idxmax()
        ]

        best_auc = data.loc[
            data["roc_auc_percent"].idxmax()
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Highest Accuracy",
            f"{best_accuracy['accuracy_percent']:.2f}%",
            best_accuracy["display_name"],
        )

        col2.metric(
            "Highest Recall",
            f"{best_recall['recall_percent']:.2f}%",
            best_recall["display_name"],
        )

        col3.metric(
            "Highest ROC-AUC",
            f"{best_auc['roc_auc_percent']:.2f}%",
            best_auc["display_name"],
        )

        st.divider()

        st.subheader("Model Performance Table")

        display_columns = [
            "display_name",
            "experiment_type",
            "method",
            "threshold",
            "accuracy_percent",
            "precision_percent",
            "recall_percent",
            "f1_percent",
            "roc_auc_percent",
        ]

        st.dataframe(
            data[display_columns],
            use_container_width=True,
            hide_index=True,
            column_config={
                "display_name": "Model",
                "experiment_type": "Experiment",
                "method": "Method",
                "threshold": st.column_config.NumberColumn(
                    "Threshold",
                    format="%.2f",
                ),
                "accuracy_percent": st.column_config.NumberColumn(
                    "Accuracy",
                    format="%.2f%%",
                ),
                "precision_percent": st.column_config.NumberColumn(
                    "Precision",
                    format="%.2f%%",
                ),
                "recall_percent": st.column_config.NumberColumn(
                    "Recall",
                    format="%.2f%%",
                ),
                "f1_percent": st.column_config.NumberColumn(
                    "F1-score",
                    format="%.2f%%",
                ),
                "roc_auc_percent": st.column_config.NumberColumn(
                    "ROC-AUC",
                    format="%.2f%%",
                ),
            },
        )

        st.divider()

        st.subheader("Performance Comparison")

        metric = st.selectbox(
            "Choose evaluation metric",
            [
                "accuracy_percent",
                "precision_percent",
                "recall_percent",
                "f1_percent",
                "roc_auc_percent",
            ],
            format_func=lambda x: {
                "accuracy_percent": "Accuracy",
                "precision_percent": "Precision",
                "recall_percent": "Recall",
                "f1_percent": "F1-score",
                "roc_auc_percent": "ROC-AUC",
            }[x],
        )

        chart_data = data.set_index(
            "display_name"
        )[[metric]]

        st.bar_chart(chart_data)

        st.divider()

        st.subheader("ROC Curves")

        if ROC_FIGURE.exists():

            st.image(
                str(ROC_FIGURE),
                caption="Figure 7: Actual ROC Curves",
                use_container_width=True,
            )

        else:

            st.warning(
                "The validated ROC figure was not found."
            )

        st.divider()

        st.subheader("Confusion Matrices")

        if CM_FIGURE.exists():

            st.image(
                str(CM_FIGURE),
                caption="Figure 8: Confusion Matrices",
                use_container_width=True,
            )

        else:

            st.warning(
                "The validated confusion matrix figure "
                "was not found."
            )

        st.divider()

        st.subheader("Additional Research Figures")

        figure_files = [
            (
                "Figure 1: Overall Performance",
                FIGURES_DIR / "Figure_1_Overall_Performance.png",
            ),
            (
                "Figure 2: Performance Heatmap",
                FIGURES_DIR / "Figure_2_Performance_Heatmap.png",
            ),
            (
                "Figure 5: Paired Bootstrap Comparisons",
                FIGURES_DIR / "Figure_5_Paired_Bootstrap_Comparisons.png",
            ),
            (
                "Figure 6: McNemar Discordant Counts",
                FIGURES_DIR / "Figure_6_McNemar_Discordant_Counts.png",
            ),
        ]

        for title, figure_path in figure_files:

            if figure_path.exists():

                with st.expander(title):

                    st.image(
                        str(figure_path),
                        use_container_width=True,
                    )


        st.divider()

        # --------------------------------------------------
        # EXTERNAL VALIDATION RESULTS
        # --------------------------------------------------

        st.subheader("External Validation Results")

        st.write(
            """
            Evaluation of the seven trained models on a separate
            external dataset. These results are reported independently
            and are not combined with the original research test set.
            """
        )

        if external_data is None:

            st.warning(
                "External validation results CSV was not found."
            )

        else:

            ext = external_data.copy()

            st.caption(
                "External dataset: 1,169 images "
                "(661 healthy and 508 bleached)."
            )

            metric_columns = {
                "accuracy": "Accuracy (%)",
                "precision": "Precision (%)",
                "recall_sensitivity": "Recall (%)",
                "specificity": "Specificity (%)",
                "f1_score": "F1-score (%)",
                "roc_auc": "ROC-AUC (%)",
            }

            for column in metric_columns:
                ext[metric_columns[column]] = ext[column] * 100

            col1, col2, col3 = st.columns(3)

            best_ext_accuracy = ext.loc[
                ext["accuracy"].idxmax()
            ]

            best_ext_auc = ext.loc[
                ext["roc_auc"].idxmax()
            ]

            best_ext_recall = ext.loc[
                ext["recall_sensitivity"].idxmax()
            ]

            col1.metric(
                "Highest External Accuracy",
                f"{best_ext_accuracy['Accuracy (%)']:.2f}%",
                best_ext_accuracy["display_name"],
            )

            col2.metric(
                "Highest External ROC-AUC",
                f"{best_ext_auc['ROC-AUC (%)']:.2f}%",
                best_ext_auc["display_name"],
            )

            col3.metric(
                "Highest External Recall",
                f"{best_ext_recall['Recall (%)']:.2f}%",
                best_ext_recall["display_name"],
            )

            st.divider()

            st.subheader("External Model Performance Table")

            external_columns = [
                "display_name",
                "threshold",
                "Accuracy (%)",
                "Precision (%)",
                "Recall (%)",
                "Specificity (%)",
                "F1-score (%)",
                "ROC-AUC (%)",
            ]

            st.dataframe(
                ext[external_columns],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "display_name": "Model",
                    "threshold": st.column_config.NumberColumn(
                        "Threshold",
                        format="%.2f",
                    ),
                    **{
                        name: st.column_config.NumberColumn(
                            name,
                            format="%.2f%%",
                        )
                        for name in metric_columns.values()
                    },
                },
            )

            st.divider()

            st.subheader("External Performance Comparison")

            external_metric = st.selectbox(
                "Choose external evaluation metric",
                list(metric_columns.values()),
                key="external_metric",
            )

            external_chart = ext.set_index(
                "display_name"
            )[[external_metric]]

            st.bar_chart(external_chart)


# --------------------------------------------------
# ABOUT MODELS
# --------------------------------------------------

elif page == "About Models":

    st.title("Model Information")

    st.write(
        """
        CoralClear AI evaluates seven EfficientNetB0
        configurations. Each model retains its own
        preprocessing pipeline and fixed classification
        threshold.
        """
    )

    for model_name, config in MODEL_CONFIG.items():

        with st.expander(model_name):

            st.write(
                MODEL_DETAILS.get(
                    model_name,
                    "EfficientNetB0 model",
                )
            )

            st.write(
                f"**Checkpoint:** `{config['file']}`"
            )

            st.write(
                f"**Preprocessing:** `{config['preprocessing']}`"
            )

            st.write(
                f"**Fixed threshold:** `{config['threshold']:.2f}`"
            )

            st.write(
                "**Classification:** "
                "Probability >= threshold means Bleached CORAL; "
                "otherwise Healthy CORAL."
            )

    st.divider()

    st.subheader("Research Dataset")

    st.markdown(
        """
        - Dataset: NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset
        - Total images: 10,419
        - Training images: 7,292
        - Validation images: 1,562
        - Test images: 1,565
        - Input dimensions: 224 × 224 × 3
        - Architecture: EfficientNetB0
        - Output: Sigmoid bleaching probability
        """
    )

    st.info(
        "The application uses the existing trained model "
        "checkpoints. It does not retrain models or modify "
        "their thresholds."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CoralClear AI | Research Project | "
    "Coral Reef Health Assessment"
)

st.caption(
    "Data attribution: NOAA Coral Reef Ecosystem Program "
    "(PIFSC/ESD). CoralClear AI is an independent research "
    "project and is not affiliated with or endorsed by NOAA."
)

st.markdown(
    "[NOAA Dataset Citation and Details]"
    "(https://www.fisheries.noaa.gov/inport/item/59195)"
)
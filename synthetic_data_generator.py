import base64
import io
from datetime import datetime
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer

def calculate_metrics(original_df, synthetic_df):
    """
    Calculate various metrics to compare original and synthetic datasets.
    """
    metrics = {}
    
    # Basic statistical metrics
    metrics['basic_stats'] = {
        'original_shape': original_df.shape,
        'synthetic_shape': synthetic_df.shape,
        'original_memory_usage': original_df.memory_usage(deep=True).sum(),
        'synthetic_memory_usage': synthetic_df.memory_usage(deep=True).sum()
    }
    
    # Data type consistency
    metrics['data_types'] = {
        'original_dtypes': original_df.dtypes.to_dict(),
        'synthetic_dtypes': synthetic_df.dtypes.to_dict()
    }
    
    # Statistical metrics for numerical columns
    numerical_cols = original_df.select_dtypes(include=['number']).columns
    metrics['numerical_metrics'] = {}
    
    for col in numerical_cols:
        original_series = pd.to_numeric(original_df[col], errors='coerce').dropna()
        synthetic_series = pd.to_numeric(synthetic_df[col], errors='coerce').dropna()

        if original_series.empty or synthetic_series.empty:
            continue

        orig_mean = original_series.mean()
        synth_mean = synthetic_series.mean()
        orig_std = original_series.std()
        synth_std = synthetic_series.std()

        ks_result = stats.ks_2samp(original_series.to_numpy(), synthetic_series.to_numpy())
        ks_stat = float(getattr(ks_result, "statistic", 0.0))
        ks_pval = float(getattr(ks_result, "pvalue", 0.0))

        metrics['numerical_metrics'][col] = {
            'mean_difference': abs(orig_mean - synth_mean) / orig_mean if orig_mean else 0,
            'std_difference': abs(orig_std - synth_std) / orig_std if orig_std else 0,
            'ks_statistic': ks_stat,
            'ks_pvalue': ks_pval,
            'distribution_similarity': 'Similar' if ks_pval > 0.05 else 'Different'
        }
    
    # Categorical metrics
    categorical_cols = original_df.select_dtypes(include=['object', 'category']).columns
    metrics['categorical_metrics'] = {}
    
    for col in categorical_cols:
        orig_counts = original_df[col].astype(str).value_counts(normalize=True)
        synth_counts = synthetic_df[col].astype(str).value_counts(normalize=True)

        # Calculate category distribution difference
        common_categories = set(orig_counts.index) & set(synth_counts.index)
        if common_categories:
            diff = sum(abs(orig_counts.get(cat, 0) - synth_counts.get(cat, 0)) for cat in common_categories)
            metrics['categorical_metrics'][col] = {
                'distribution_difference': diff,
                'category_coverage': len(common_categories) / len(set(orig_counts.index) | set(synth_counts.index))
            }
    
    # Correlation structure preservation
    if len(numerical_cols) > 1:
        orig_corr = original_df[numerical_cols].corr().fillna(0)
        synth_corr = synthetic_df[numerical_cols].corr().fillna(0)
        corr_diff = np.nanmean(np.abs(orig_corr - synth_corr))
        metrics['correlation_preservation'] = {
            'mean_correlation_difference': corr_diff,
            'correlation_preserved': corr_diff < 0.1
        }
    
    return metrics

def generate_report(metrics, original_df, synthetic_df):
    """
    Generate a comprehensive report comparing original and synthetic datasets.
    """
    report = []
    report.append("# Synthetic Data Generation Report")
    report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Basic Information
    report.append("## Basic Information")
    report.append(f"- Original Dataset Shape: {metrics['basic_stats']['original_shape']}")
    report.append(f"- Synthetic Dataset Shape: {metrics['basic_stats']['synthetic_shape']}")
    report.append(f"- Original Memory Usage: {metrics['basic_stats']['original_memory_usage'] / 1024:.2f} KB")
    report.append(f"- Synthetic Memory Usage: {metrics['basic_stats']['synthetic_memory_usage'] / 1024:.2f} KB\n")
    
    # Numerical Metrics
    report.append("## Numerical Metrics")
    for col, col_metrics in metrics['numerical_metrics'].items():
        report.append(f"### {col}")
        report.append(f"- Mean Difference: {col_metrics['mean_difference']*100:.2f}%")
        report.append(f"- Standard Deviation Difference: {col_metrics['std_difference']*100:.2f}%")
        report.append(f"- Distribution Similarity: {col_metrics['distribution_similarity']}")
        report.append(f"- KS Test p-value: {col_metrics['ks_pvalue']:.4f}\n")
    
    # Categorical Metrics
    if metrics['categorical_metrics']:
        report.append("## Categorical Metrics")
        for col, col_metrics in metrics['categorical_metrics'].items():
            report.append(f"### {col}")
            report.append(f"- Distribution Difference: {col_metrics['distribution_difference']*100:.2f}%")
            report.append(f"- Category Coverage: {col_metrics['category_coverage']*100:.2f}%\n")
    
    # Correlation Structure
    if 'correlation_preservation' in metrics:
        report.append("## Correlation Structure")
        report.append(f"- Mean Correlation Difference: {metrics['correlation_preservation']['mean_correlation_difference']:.4f}")
        report.append(f"- Correlation Structure Preserved: {'Yes' if metrics['correlation_preservation']['correlation_preserved'] else 'No'}\n")
    
    # Overall Assessment
    report.append("## Overall Assessment")
    numerical_metrics = list(metrics['numerical_metrics'].values())
    categorical_metrics = list(metrics['categorical_metrics'].values())

    numerical_similarity = (
        np.mean([m['distribution_similarity'] == 'Similar' for m in numerical_metrics]) * 100
        if numerical_metrics else 100
    )
    categorical_similarity = (
        np.mean([m['category_coverage'] for m in categorical_metrics]) * 100
        if categorical_metrics else 100
    )

    report.append(f"- Numerical Data Similarity: {numerical_similarity:.2f}%")
    report.append(f"- Categorical Data Similarity: {categorical_similarity:.2f}%")

    correlation_score = None
    if 'correlation_preservation' in metrics:
        correlation_score = max(0.0, (1 - metrics['correlation_preservation']['mean_correlation_difference']) * 100)
        report.append(f"- Correlation Structure Score: {correlation_score:.2f}%")

    score_components: list[float] = [float(numerical_similarity), float(categorical_similarity)]
    if correlation_score is not None:
        score_components.append(float(correlation_score))

    overall_score = float(sum(score_components) / len(score_components)) if score_components else 0.0
    report.append(f"\nOverall Synthetic Data Quality Score: {overall_score:.2f}%")
    
    return "\n".join(report)


def _compute_dataframe_signature(df: Optional[pd.DataFrame]) -> Optional[int]:
    """Create a lightweight signature for a dataframe to detect changes."""
    if df is None:
        return None
    try:
        hashed = pd.util.hash_pandas_object(df, index=True).sum()
        return int(hashed)
    except Exception:
        # Fallback to hashing column names and shape only
        return hash((tuple(df.columns), df.shape))


def _clear_sdg_session_state() -> None:
    """Remove cached synthetic generation artefacts from session state."""
    for key in (
        "sdg_synthetic_df",
        "sdg_metrics",
        "sdg_report",
        "sdg_download_csv",
        "sdg_last_params",
        "sdg_last_error",
        "sdg_last_generated",
    ):
        if key in st.session_state:
            del st.session_state[key]


def _reset_sdg_controls() -> None:
    """Reset Streamlit widget keys tied to the generator when the dataset changes."""
    for key in (
        "synthetic_model_select",
        "synthetic_samples_slider",
        "synthetic_epochs_input",
        "synthetic_training_rows_input",
        "synthetic_distribution_select",
    ):
        if key in st.session_state:
            del st.session_state[key]


def _render_generation_outputs(
    original_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metrics: dict,
    report: str,
) -> None:
    """Render the synthetic data analysis UI using cached artefacts."""
    st.success("✅ Synthetic data is ready and cached for this dataset.")

    st.subheader("🔍 Synthetic Data Preview")
    st.dataframe(synthetic_df.head(), use_container_width=True)

    st.subheader("📊 Data Analysis")
    tab1, tab2, tab3 = st.tabs(["Statistical Summary", "Visualizations", "Quality Report"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original Data Statistics**")
            st.dataframe(original_df.describe())
        with col2:
            st.markdown("**Synthetic Data Statistics**")
            st.dataframe(synthetic_df.describe())

    with tab2:
        numeric_cols = original_df.select_dtypes(include=["number"]).columns.tolist()
        if numeric_cols:
            selected_col = st.selectbox(
                "Select column for distribution comparison",
                numeric_cols,
                key="synthetic_distribution_select",
            )

            original_values = original_df[selected_col].dropna()
            synthetic_values = synthetic_df[selected_col].dropna()

            sample_limit = 10000
            if len(original_values) > sample_limit:
                original_values = original_values.sample(sample_limit, random_state=42)
            if len(synthetic_values) > sample_limit:
                synthetic_values = synthetic_values.sample(sample_limit, random_state=42)

            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            sns.histplot(x=original_values.to_numpy(), ax=ax[0], kde=True, color="#667eea")
            ax[0].set_title(f"Original: {selected_col}")
            ax[0].grid(True, alpha=0.3)

            sns.histplot(x=synthetic_values.to_numpy(), ax=ax[1], kde=True, color="#764ba2")
            ax[1].set_title(f"Synthetic: {selected_col}")
            ax[1].grid(True, alpha=0.3)

            st.pyplot(fig)

            if len(numeric_cols) > 1:
                st.subheader("Correlation Structure Comparison")
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
                sns.heatmap(original_df[numeric_cols].corr().fillna(0), ax=ax1, cmap="viridis", annot=False)
                ax1.set_title("Original Data Correlation")
                sns.heatmap(synthetic_df[numeric_cols].corr().fillna(0), ax=ax2, cmap="viridis", annot=False)
                ax2.set_title("Synthetic Data Correlation")
                st.pyplot(fig)
        else:
            st.warning("No numerical columns available for visualization.")

    with tab3:
        st.markdown(report)

        report_bytes = report.encode("utf-8")
        b64_report = base64.b64encode(report_bytes).decode()
        href_report = (
            f'<a href="data:text/markdown;base64,{b64_report}" '
            'download="synthetic_data_report.md" class="btn">📥 Download Quality Report</a>'
        )
        st.markdown(href_report, unsafe_allow_html=True)

    csv_bytes = st.session_state.get("sdg_download_csv")
    if csv_bytes is None:
        csv_bytes = synthetic_df.to_csv(index=False).encode("utf-8")
        st.session_state["sdg_download_csv"] = csv_bytes

    b64_csv = base64.b64encode(csv_bytes).decode()
    href_csv = (
        f'<a href="data:file/csv;base64,{b64_csv}" '
        'download="synthetic_data.csv" class="btn">📥 Download Synthetic Data (CSV)</a>'
    )
    st.markdown(href_csv, unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def _cached_generate_data(_df, model_option, num_samples, epochs, train_rows):
    """Helper to cache the expensive data generation step."""
    try:
        train_df = _df
        if train_rows and len(_df) > train_rows:
            train_df = _df.sample(train_rows, random_state=42)

        metadata_sample = train_df
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(metadata_sample)

        if model_option == "Gaussian Copula":
            synthesizer = GaussianCopulaSynthesizer(metadata)
        else:
            synthesizer = CTGANSynthesizer(metadata, epochs=epochs)

        synthesizer.fit(train_df)
        synthetic_data = synthesizer.sample(num_rows=num_samples)
        return synthetic_data, None
    except Exception as e:
        return None, str(e)


def generate_synthetic_data(
    uploaded_file,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.DataFrame], bool, Optional[str]]:
    """
    Generate synthetic data from an uploaded CSV file or existing DataFrame.
    
    Args:
        uploaded_file: The uploaded file object from Streamlit
        df: Optional existing DataFrame if file is already loaded
        
    Returns:
        tuple: (synthetic_data, success, error_message)
    """
    try:
        sdg_df = df.copy() if df is not None else None
        if sdg_df is None:
            if uploaded_file:
                content = uploaded_file.read()
                if not content:
                    return None, False, "The uploaded file is empty. Please upload a valid CSV file."
                sdg_df = pd.read_csv(io.BytesIO(content))
            else:
                return None, False, "No data provided."

        if sdg_df.empty:
            return None, False, "The dataset is empty. Please check your data."

        if sdg_df.isnull().values.any():
            warning_msg = (
                "The dataset contains missing values. Please preprocess the data to handle nulls before generating synthetic samples."
            )
            st.warning(warning_msg)
            _clear_sdg_session_state()
            return None, False, warning_msg

        df_signature = _compute_dataframe_signature(sdg_df)
        stored_signature = st.session_state.get("sdg_source_hash")
        if df_signature != stored_signature:
            _clear_sdg_session_state()
            _reset_sdg_controls()
            st.session_state["sdg_source_hash"] = df_signature

        st.subheader("📄 Original Data Preview")
        st.dataframe(sdg_df.head())

        if "synthetic_samples_slider" not in st.session_state:
            st.session_state.synthetic_samples_slider = min(200, max(10, len(sdg_df)))

        if "synthetic_epochs_input" not in st.session_state:
            st.session_state.synthetic_epochs_input = 30

        if "synthetic_training_rows_input" not in st.session_state:
            default_rows = min(len(sdg_df), 5000)
            st.session_state.synthetic_training_rows_input = max(500, default_rows)
            if st.session_state.synthetic_training_rows_input > len(sdg_df):
                st.session_state.synthetic_training_rows_input = len(sdg_df)

        model_option = st.selectbox(
            "Select Model for Data Generation",
            ("Gaussian Copula", "CTGAN"),
            key="synthetic_model_select",
        )

        col1, col2 = st.columns(2)

        with col1:
            num_samples = st.slider(
                "Number of Synthetic Data Rows",
                min_value=10,
                max_value=max(500, len(sdg_df)),
                value=st.session_state.synthetic_samples_slider,
                step=10,
                key="synthetic_samples_slider",
                help="Select how many synthetic rows to create.",
            )

        with col2:
            epochs_disabled = model_option != "CTGAN"
            epochs = int(
                st.number_input(
                    "Training Epochs (CTGAN)",
                    min_value=1,
                    max_value=2000,
                    step=1,
                    key="synthetic_epochs_input",
                    help="Control the training duration for CTGAN. Higher values can improve fidelity at the cost of time.",
                    disabled=epochs_disabled,
                )
            )

        with st.expander("⚙️ Advanced Generation Settings", expanded=False):
            step_value = 100 if len(sdg_df) > 1000 else max(1, len(sdg_df) // 20 or 1)
            training_rows = int(
                st.number_input(
                    "Training Dataset Rows",
                    min_value=min(len(sdg_df), 200) if len(sdg_df) > 200 else len(sdg_df),
                    max_value=len(sdg_df),
                    step=step_value,
                    value=st.session_state.synthetic_training_rows_input,
                    key="synthetic_training_rows_input",
                    help="Limit how many rows from the original dataset are used to train the synthesizer. Smaller values train faster but may reduce fidelity.",
                )
            )
            st.caption(
                f"Currently using {training_rows:,} of {len(sdg_df):,} available rows for training."
            )

        trigger_generation = st.button("Generate Synthetic Data", key="generate_synthetic_button")

        if trigger_generation:
            st.session_state["sdg_last_error"] = None
            with st.spinner(
                f"Training {model_option} model on {training_rows if len(sdg_df) > training_rows else len(sdg_df)} rows and generating {num_samples} rows..."
            ):
                effective_epochs = epochs if model_option == "CTGAN" else 0
                synthetic_data, error = _cached_generate_data(
                    sdg_df, model_option, num_samples, effective_epochs, training_rows
                )

            if error:
                error_msg = f"Error during synthetic data generation: {error}"
                _clear_sdg_session_state()
                st.session_state["sdg_last_error"] = error_msg
            elif synthetic_data is None:
                fallback_error = (
                    "Synthetic data generation returned no results. Please adjust your parameters and try again."
                )
                _clear_sdg_session_state()
                st.session_state["sdg_last_error"] = fallback_error
            else:
                metrics = calculate_metrics(sdg_df, synthetic_data)
                report = generate_report(metrics, sdg_df, synthetic_data)
                st.session_state["sdg_synthetic_df"] = synthetic_data
                st.session_state["sdg_metrics"] = metrics
                st.session_state["sdg_report"] = report
                st.session_state["sdg_download_csv"] = synthetic_data.to_csv(index=False).encode("utf-8")
                st.session_state["sdg_last_params"] = {
                    "model": model_option,
                    "num_samples": num_samples,
                    "epochs": effective_epochs,
                    "training_rows": training_rows,
                }
                st.session_state["sdg_last_generated"] = datetime.now().isoformat()
                st.session_state["sdg_last_error"] = None

        stored_data = st.session_state.get("sdg_synthetic_df")
        stored_metrics = st.session_state.get("sdg_metrics")
        stored_report = st.session_state.get("sdg_report")
        last_error = st.session_state.get("sdg_last_error")

        if stored_data is not None and st.session_state.get("sdg_source_hash") == df_signature:
            if stored_metrics is None:
                stored_metrics = calculate_metrics(sdg_df, stored_data)
                st.session_state["sdg_metrics"] = stored_metrics
            if stored_report is None:
                stored_report = generate_report(stored_metrics, sdg_df, stored_data)
                st.session_state["sdg_report"] = stored_report

            _render_generation_outputs(sdg_df, stored_data, stored_metrics, stored_report)
            return stored_data, True, None

        if last_error:
            st.error(f"❌ {last_error}")
            st.info(
                "💡 Tip: Ensure your dataset is clean (no NaNs), has varied distributions, and consider trying a different model or parameters."
            )
            return None, False, last_error

    except Exception as e:
        error_msg = f"An unexpected error occurred: {str(e)}"
        st.error(f"❌ {error_msg}")
        return None, False, error_msg

    return None, False, None
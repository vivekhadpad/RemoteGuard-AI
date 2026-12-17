"""
Page 4 (Sidebar): EMSCAD Dataset Explorer & EDA Visualizations.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from src.data_loader import load_dataset, summarize_dataset
from src.ui_utils import (
    ROOT_DIR,
    init_session_state,
    load_custom_css,
    render_disclaimer,
    render_page_header,
)

st.set_page_config(
    page_title="Dataset Explorer | RemoteGuard AI",
    page_icon="🛡️",
    layout="wide",
)

load_custom_css()
init_session_state()

render_page_header(
    "EMSCAD Dataset Explorer",
    "Inspect the Employment Scam Aegean Dataset (EMSCAD): class imbalance, missing-value profile, duplicate diagnostics, and exploratory visualizations.",
)


@st.cache_data(show_spinner=False)
def _load_cached_dataset():
    df = load_dataset(base_dir=ROOT_DIR)
    summary = summarize_dataset(df)
    return df, summary


try:
    df_raw, summary = _load_cached_dataset()
except Exception as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Advertisements", f"{summary['total_records']:,}")
c2.metric("Legitimate (0)", f"{summary['legitimate_records']:,}")
c3.metric("Fraudulent (1)", f"{summary['fraudulent_records']:,} ({summary['fraud_percentage']}%)")
c4.metric("Imbalance Ratio", f"{summary['imbalance_ratio']}:1")

st.caption(
    f"Source: {summary['source']} | Shape: {summary['shape'][0]:,} rows × {summary['shape'][1]} columns | "
    f"Exact duplicates: {summary['duplicate_rows']} | Content-identical rows (excluding job_id): {summary['duplicate_content_rows']}"
)

tab_overview, tab_missing, tab_figs, tab_preview = st.tabs(
    ["Distribution Overview", "Missing Value Analysis", "EDA Visualizations", "Dataset Preview"]
)

with tab_overview:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Class Distribution")
        class_df = pd.DataFrame(
            {
                "Class": ["Legitimate (0)", "Fraudulent (1)"],
                "Count": [summary["legitimate_records"], summary["fraudulent_records"]],
                "Percentage (%)": [
                    round(100 - summary["fraud_percentage"], 2),
                    summary["fraud_percentage"],
                ],
            }
        )
        st.dataframe(class_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### Top Industries by Posting Volume")
        ind_counts = df_raw["industry"].fillna("Unspecified").value_counts().head(10).reset_index()
        ind_counts.columns = ["Industry", "Postings"]
        st.dataframe(ind_counts, use_container_width=True, hide_index=True)

with tab_missing:
    st.markdown("#### Missing Value Profile Across EMSCAD Columns")
    missing_rows = [
        {
            "Column": col,
            "Missing Count": info["count"],
            "Missing (%)": info["percentage"],
            "Data Type": str(df_raw[col].dtype),
        }
        for col, info in summary["missing_values"].items()
    ]
    missing_df = pd.DataFrame(missing_rows).sort_values("Missing Count", ascending=False)
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

with tab_figs:
    st.markdown("#### Generated Exploratory Data Analysis Figures")
    fig_dir = ROOT_DIR / "reports" / "figures"
    eda_files = [
        ("Class Distribution (Legitimate vs. Fraudulent)", "01_class_distribution.png"),
        ("Missing Values Across Attributes", "02_missing_values.png"),
        ("Employment Type Distribution", "03_employment_type_distribution.png"),
        ("Required Education Distribution", "04_education_distribution.png"),
        ("Required Experience Distribution", "05_experience_distribution.png"),
        ("Top Industries Distribution", "06_industry_distribution.png"),
        ("Description Character Length Distribution", "07_description_length_distribution.png"),
        ("Salary Range Availability", "08_salary_availability.png"),
        ("Company Logo Availability", "09_company_logo_availability.png"),
        ("Structured Fraud Characteristics", "10_fraudulent_characteristics.png"),
    ]
    available = [(title, fig_dir / fname) for title, fname in eda_files if (fig_dir / fname).exists()]
    if not available:
        st.warning("No EDA figures found in `reports/figures/`. Run `python -m src.eda` to generate them.")
    else:
        for i in range(0, len(available), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(available):
                    title, path = available[i + j]
                    with cols[j]:
                        st.markdown(f"**{title}**")
                        st.image(str(path), use_container_width=True)

with tab_preview:
    st.markdown("#### Sample EMSCAD Records")
    filter_opt = st.selectbox("Filter Class", ["All", "Fraudulent (1)", "Legitimate (0)"])
    preview_df = df_raw.copy()
    if filter_opt == "Fraudulent (1)":
        preview_df = preview_df[preview_df["fraudulent"] == 1]
    elif filter_opt == "Legitimate (0)":
        preview_df = preview_df[preview_df["fraudulent"] == 0]
    cols_to_show = [
        "job_id",
        "title",
        "location",
        "salary_range",
        "employment_type",
        "has_company_logo",
        "telecommuting",
        "fraudulent",
    ]
    st.dataframe(preview_df[cols_to_show].head(50), use_container_width=True, hide_index=True)

render_disclaimer()

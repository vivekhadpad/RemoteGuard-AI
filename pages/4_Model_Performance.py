"""
Page 5 (Sidebar): Model Performance, Calibration, and Baseline Comparison.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui_utils import (
    ROOT_DIR,
    init_session_state,
    load_custom_css,
    load_metrics_json,
    render_disclaimer,
    render_page_header,
)

st.set_page_config(
    page_title="Model Performance | RemoteGuard AI",
    page_icon="🛡️",
    layout="wide",
)

load_custom_css()
init_session_state()

render_page_header(
    "Experimental Model Performance & Evaluation",
    "Verified evaluation metrics computed strictly on the held-out 15% EMSCAD test split after validation-set sigmoid calibration and threshold optimization.",
)

metrics_data = load_metrics_json()
if metrics_data is None:
    st.error("Evaluation metrics not found (`reports/model_metrics.json`). Run `python -m src.train_model` first.")
    st.stop()

primary = metrics_data["primary_model_metrics"]
splits = metrics_data["dataset_splits"]
timings = metrics_data["timings_sec"]
thresh_opt = metrics_data["threshold_optimization"]

# KPI Metrics Row
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Accuracy", f"{primary['accuracy']:.4f}")
k2.metric("Precision (Fraud)", f"{primary['precision']:.4f}")
k3.metric("Recall (Fraud)", f"{primary['recall']:.4f}")
k4.metric("F1-Score (Fraud)", f"{primary['f1_score']:.4f}")
k5.metric("PR-AUC", f"{primary['pr_auc']:.4f}")
k6.metric("ROC-AUC", f"{primary['roc_auc']:.4f}")

# Dataset Split & Timing Summary
st.markdown("### Partition & Runtime Summary")
s1, s2, s3, s4 = st.columns(4)
s1.metric("Training Records (70%)", f"{splits['train_records']:,}", f"{splits['train_fraudulent']} fraud")
s2.metric("Validation Records (15%)", f"{splits['validation_records']:,}", f"{splits['validation_fraudulent']} fraud")
s3.metric("Test Records (15%)", f"{splits['test_records']:,}", f"{splits['test_fraudulent']} fraud / {splits['test_legitimate']} legit")
s4.metric(
    "Selected Threshold",
    f"{thresh_opt['classification_threshold']:.4f}",
    f"Train: {timings['linear_svm_training']}s | Test pred: {timings['test_prediction_total']}s",
)

# Model Comparison Table
st.markdown("### Model Comparison on Identical Held-Out Test Set")
comp_df = pd.DataFrame(metrics_data["model_comparison"])
display_cols = [
    "model_name",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "pr_auc",
    "roc_auc",
    "true_positive",
    "false_positive",
    "false_negative",
    "training_time_sec",
]
st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)

# Confusion Matrix & Model Comparison Charts
c1, c2 = st.columns(2)
cm_path = ROOT_DIR / "reports" / "confusion_matrix.png"
comp_chart_path = ROOT_DIR / "reports" / "figures" / "model_comparison.png"
with c1:
    st.markdown("#### Confusion Matrix (Calibrated Linear SVM)")
    if cm_path.exists():
        st.image(str(cm_path), use_container_width=True)
with c2:
    st.markdown("#### Baseline vs. Proposed Model Comparison")
    if comp_chart_path.exists():
        st.image(str(comp_chart_path), use_container_width=True)

# ROC, PR, and Threshold Optimization Curves
c3, c4 = st.columns(2)
roc_path = ROOT_DIR / "reports" / "figures" / "roc_curve.png"
pr_path = ROOT_DIR / "reports" / "figures" / "pr_curve.png"
with c3:
    st.markdown("#### ROC Curve")
    if roc_path.exists():
        st.image(str(roc_path), use_container_width=True)
with c4:
    st.markdown("#### Precision-Recall Curve (Imbalance Focus)")
    if pr_path.exists():
        st.image(str(pr_path), use_container_width=True)

thresh_path = ROOT_DIR / "reports" / "figures" / "threshold_optimization.png"
if thresh_path.exists():
    st.markdown("#### Validation Threshold Optimization Curve")
    st.image(str(thresh_path), use_container_width=True)

# Error Analysis Explanation
st.markdown("### Interpreting False Positives vs. False Negatives")
ea1, ea2 = st.columns(2)
with ea1:
    st.markdown(
        f"""
        <div class="rg-card">
            <div class="rg-card-title">False Positives (FP = {primary['false_positive']})</div>
            <p style="color:#CBD5E1; font-size:0.92rem; line-height:1.55;">
                Legitimate job postings flagged as <em>Potentially Fraudulent</em>. This typically occurs
                when genuine startups or staffing agencies omit a company profile/logo, mention urgent
                hiring, or use informal language. In a screening workflow, a false positive only
                prompts extra manual verification by the candidate.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with ea2:
    st.markdown(
        f"""
        <div class="rg-card">
            <div class="rg-card-title">False Negatives (FN = {primary['false_negative']})</div>
            <p style="color:#CBD5E1; font-size:0.92rem; line-height:1.55;">
                Fraudulent postings misclassified as <em>Likely Legitimate</em>. This can happen when
                scammers copy well-written corporate descriptions from real employers or mask external
                contact links. Because false negatives expose job seekers to financial or identity harm,
                optimizing fraudulent-class F1 and PR-AUC alongside independent heuristic warnings is critical.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

cls_report_path = ROOT_DIR / "reports" / "classification_report.txt"
if cls_report_path.exists():
    with st.expander("View Full Scikit-Learn Classification Report"):
        st.code(cls_report_path.read_text(encoding="utf-8"), language="text")

render_disclaimer()

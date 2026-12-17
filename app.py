"""
RemoteGuard AI - Home Dashboard
Machine Learning-Based Detection of Fraudulent Job Advertisements
Using Hybrid TF-IDF, Structured Features, and Calibrated Linear SVM.
"""

from __future__ import annotations

import streamlit as st

from src.ui_utils import (
    get_cached_model_bundle,
    init_session_state,
    load_custom_css,
    load_metrics_json,
    render_disclaimer,
    render_page_header,
)

st.set_page_config(
    page_title="RemoteGuard AI | Job Fraud Screening",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()
init_session_state()

with st.sidebar:
    st.markdown("### REMOTE GUARD AI")
    st.caption("Recruitment Security Analytics")
    st.divider()
    bundle, bundle_err = get_cached_model_bundle()
    if bundle is not None:
        st.success("Model Bundle: Loaded")
        st.caption(f"Threshold: `{bundle.threshold:.4f}` | LinearSVC (Calibrated)")
    else:
        st.error("Model Bundle: Not Loaded")
        st.caption("Run `python -m src.train_model` to train and save artifacts.")

render_page_header(
    "REMOTE GUARD AI — Recruitment Fraud Screening Platform",
    "Preliminary machine-learning and rule-based detection of fraudulent remote and general job advertisements using Hybrid TF-IDF and Calibrated Linear SVM.",
)

metrics_data = load_metrics_json()
ds_summary = metrics_data.get("dataset_summary", {}) if metrics_data else {}
primary = metrics_data.get("primary_model_metrics", {}) if metrics_data else {}

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    total_rec = ds_summary.get("total_records", 17880)
    st.markdown(
        f"""
        <div class="rg-card">
            <div class="rg-card-title">EMSCAD Dataset</div>
            <div class="rg-card-value">{total_rec:,}</div>
            <div class="rg-card-note">
                Legitimate: {ds_summary.get('legitimate_records', 17014):,} | Fraud: {ds_summary.get('fraudulent_records', 866):,} ({ds_summary.get('fraud_percentage', 4.84)}%)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    f1_val = primary.get("f1_score")
    f1_str = f"{f1_val:.4f}" if isinstance(f1_val, (int, float)) else "Pending Training"
    st.markdown(
        f"""
        <div class="rg-card">
            <div class="rg-card-title">Fraud Class F1-Score</div>
            <div class="rg-card-value">{f1_str}</div>
            <div class="rg-card-note">Held-out test split (15% stratified)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    pr_val = primary.get("pr_auc")
    pr_str = f"{pr_val:.4f}" if isinstance(pr_val, (int, float)) else "Pending Training"
    st.markdown(
        f"""
        <div class="rg-card">
            <div class="rg-card-title">Fraud Class PR-AUC</div>
            <div class="rg-card-value">{pr_str}</div>
            <div class="rg-card-note">Imbalance-sensitive area under PR curve</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col4:
    thresh = bundle.threshold if bundle else None
    t_str = f"{thresh:.4f}" if isinstance(thresh, float) else "Pending"
    st.markdown(
        f"""
        <div class="rg-card">
            <div class="rg-card-title">Operating Threshold</div>
            <div class="rg-card-value">{t_str}</div>
            <div class="rg-card-note">Sigmoid-calibrated probability cutoff</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### System Purpose & Methodology")
left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.markdown(
        """
        <div class="rg-card">
            <h4 style="margin-top:0;">Why RemoteGuard AI?</h4>
            <p style="color:#CBD5E1; line-height:1.6;">
                Online and remote recruitment scams frequently exploit job seekers through advance
                registration fees, fake equipment-deposit schemes, phishing emails hosted on free webmail
                services, and high-pressure urgency tactics. RemoteGuard AI combines traditional Natural
                Language Processing with domain-engineered recruitment metadata to screen job postings
                before candidates share sensitive personal or financial information.
            </p>
            <ul style="color:#CBD5E1; line-height:1.6;">
                <li><strong>Word-Level TF-IDF:</strong> Unigrams &amp; bigrams capturing lexical fraud phrases and legitimate role semantics.</li>
                <li><strong>Character-Level TF-IDF:</strong> Character n-grams (3–4) detecting obfuscated words, typos, and suspicious formatting.</li>
                <li><strong>Nine Structured Features:</strong> Metadata completeness, salary/logo presence, description length, and pattern flags scaled via MaxAbsScaler.</li>
                <li><strong>Calibrated Linear SVM:</strong> Class-weighted LinearSVC paired with validation-set sigmoid calibration and threshold optimization.</li>
                <li><strong>Independent Fraud Rule Engine:</strong> Transparent heuristic warnings displayed separately from ML inference.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right_col:
    st.markdown(
        """
        <div class="rg-card">
            <h4 style="margin-top:0;">Primary vs. Baseline Models</h4>
            <p style="color:#CBD5E1; line-height:1.55;">
                All models are evaluated on the exact same leakage-free 15% held-out test set from EMSCAD:
            </p>
            <ul style="color:#CBD5E1; line-height:1.7;">
                <li><strong>Majority Class Baseline:</strong> Reference lower bound (zero fraud recall).</li>
                <li><strong>TF-IDF + Logistic Regression:</strong> Balanced linear baseline.</li>
                <li><strong>TF-IDF + Random Forest:</strong> Balanced ensemble tree baseline.</li>
                <li><strong>Proposed Hybrid Linear SVM:</strong> Word TF-IDF + Char TF-IDF + 9 Structured Features + Calibrated LinearSVC.</li>
            </ul>
            <p style="color:#94A3B8; font-size:0.86rem; margin-bottom:0;">
                Strictly traditional machine learning — no neural networks, deep learning, or generative LLMs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### Fraud Detection Workflow")
w1, w2, w3, w4, w5 = st.columns(5)
workflow_steps = [
    ("Step 1", "Input & Validation", "Collect job posting text, structured metadata, and optional recruiter contact fields."),
    ("Step 2", "Deterministic Cleaning", "Strip HTML tags, normalize whitespace, and merge 5 core text columns identically to training."),
    ("Step 3", "Hybrid Feature Fusion", "Extract Word TF-IDF, Char TF-IDF, and 9 MaxAbs-scaled structured features into a sparse matrix."),
    ("Step 4", "Calibrated Linear SVM", "Compute margin score, apply sigmoid calibration, and classify using validation-selected threshold."),
    ("Step 5", "Rule Audit & Report", "Run 9 independent fraud warning rules and generate explainable indicators and PDF/CSV reports."),
]
for col, (step_num, step_title, step_desc) in zip([w1, w2, w3, w4, w5], workflow_steps):
    with col:
        st.markdown(
            f"""
            <div class="rg-step-box">
                <div class="rg-step-num">{step_num}</div>
                <div style="font-weight:600; margin:0.25rem 0; color:#F1F5F9;">{step_title}</div>
                <div style="font-size:0.84rem; color:#94A3B8; line-height:1.45;">{step_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("### Navigate Platform Modules")
n1, n2, n3, n4, n5 = st.columns(5)
with n1:
    st.page_link("pages/1_Job_Scanner.py", label="Job Fraud Detection", use_container_width=True)
with n2:
    st.page_link("pages/2_Fraud_Analysis.py", label="Fraud Analysis", use_container_width=True)
with n3:
    st.page_link("pages/3_Dataset_Explorer.py", label="Dataset Explorer", use_container_width=True)
with n4:
    st.page_link("pages/4_Model_Performance.py", label="Model Performance", use_container_width=True)
with n5:
    st.page_link("pages/5_About.py", label="About Project", use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)
render_disclaimer()

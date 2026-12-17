"""
Page 3 (Sidebar): Fraud Analysis & Rule-Based Pattern Audit.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.feature_engineering import extract_structured_features_dict
from src.fraud_rules import evaluate_fraud_rules
from src.preprocessing import preprocess_record
from src.ui_utils import (
    init_session_state,
    load_custom_css,
    render_disclaimer,
    render_page_header,
)

st.set_page_config(
    page_title="Fraud Analysis | RemoteGuard AI",
    page_icon="🛡️",
    layout="wide",
)

load_custom_css()
init_session_state()

render_page_header(
    "Fraud Pattern & Heuristic Rule Analysis",
    "Inspect suspicious phrases, advance payment indicators, urgency language, suspicious recruiter contact channels, and company metadata completeness independently of ML scores.",
)

latest_input = st.session_state.get("latest_scan_input")
latest_result = st.session_state.get("latest_scan_result")

mode = st.radio(
    "Analysis Source",
    options=["Use Latest Scanned Advertisement", "Analyze Custom Text Directly"],
    horizontal=True,
)

target_record = None
if mode == "Use Latest Scanned Advertisement":
    if latest_input:
        target_record = latest_input
        st.info(
            f"Inspecting latest scanned job: **{latest_input.get('title') or '(Untitled)'}** "
            f"(ML Prediction: **{latest_result['predicted_category']}**, "
            f"Calibrated Prob: **{latest_result['calibrated_probability_pct']:.2f}%**)"
        )
    else:
        st.info("No job advertisement has been scanned yet in this session. Scan one in Job Scanner or switch to 'Analyze Custom Text Directly'.")
else:
    with st.form("fraud_audit_form"):
        c1, c2 = st.columns(2)
        with c1:
            t_title = st.text_input("Job Title", placeholder="e.g., Remote Payroll Assistant")
            t_email = st.text_input("Recruiter Email", placeholder="e.g., hiring@gmail.com")
            t_web = st.text_input("Company Website", placeholder="e.g., http://example.xyz")
        with c2:
            t_logo = st.checkbox("Company Logo Available")
            t_sal = st.text_input("Salary Range", placeholder="e.g., 80000-120000")
            t_profile = st.text_area("Company Profile", height=80)
        t_desc = st.text_area("Job Description / Text to Audit", height=140)
        t_req = st.text_area("Requirements", height=80)
        if st.form_submit_button("Run Rule-Based Audit", type="primary"):
            target_record = {
                "title": t_title,
                "company_profile": t_profile,
                "description": t_desc,
                "requirements": t_req,
                "salary_range": t_sal,
                "has_company_logo": int(t_logo),
                "recruiter_email": t_email,
                "company_website": t_web,
            }

if target_record:
    warnings = evaluate_fraud_rules(target_record)
    processed = preprocess_record(target_record)
    struct_feats = extract_structured_features_dict(processed)

    payment_warnings = [w for w in warnings if w["category"] == "Payment"]
    urgency_warnings = [w for w in warnings if w["category"] == "Urgency"]
    contact_warnings = [w for w in warnings if w["category"] == "Contact"]
    company_warnings = [w for w in warnings if w["category"] == "Company Information"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Payment Indicators", len(payment_warnings))
    c2.metric("Urgency / Income Indicators", len(urgency_warnings))
    c3.metric("Suspicious Contact Indicators", len(contact_warnings))
    c4.metric("Missing Company Info", len(company_warnings))

    st.markdown("### Category Breakdown")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Advance Payment & Fee Indicators")
        if payment_warnings:
            for w in payment_warnings:
                st.error(f"**{w['title']}** — Detected: `{w['detected_indicator']}`\n\n{w['explanation']}")
        else:
            st.success("No advance payment, registration, training, or equipment deposit patterns detected.")

        st.markdown("#### Urgency & Income Indicators")
        if urgency_warnings:
            for w in urgency_warnings:
                st.warning(f"**{w['title']}** — Detected: `{w['detected_indicator']}`\n\n{w['explanation']}")
        else:
            st.success("No high-pressure urgency or unrealistic income lures detected.")

    with col_b:
        st.markdown("#### Suspicious Email & Domain Indicators")
        if contact_warnings:
            for w in contact_warnings:
                st.warning(f"**{w['title']}** — Detected: `{w['detected_indicator']}`\n\n{w['explanation']}")
        else:
            st.success("No free-webmail, unofficial messaging, or suspicious domain mismatches detected.")

        st.markdown("#### Missing Company Information")
        if company_warnings:
            for w in company_warnings:
                st.info(f"**{w['title']}** — {w['detected_indicator']}\n\n{w['explanation']}")
        else:
            st.success("Company profile, requirements, and description completeness checks passed.")

    st.markdown("### Extracted Structured Features (9 Domain Signals)")
    feat_rows = [{"Feature Name": k, "Extracted Value": v} for k, v in struct_feats.items()]
    st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

    if latest_result and mode == "Use Latest Scanned Advertisement":
        st.markdown("### Top Suspicious Lexical Phrases (Linear SVM Weights)")
        if latest_result.get("suspicious_drivers"):
            st.dataframe(pd.DataFrame(latest_result["suspicious_drivers"]), use_container_width=True, hide_index=True)
        else:
            st.info("No positive fraud-leaning TF-IDF word n-grams exceeded the display threshold.")

render_disclaimer()

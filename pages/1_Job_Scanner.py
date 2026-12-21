"""
Page 2 & 3: Job Fraud Detection Scanner, Prediction Results, and Batch CSV Screening.
"""

import pandas as pd
import streamlit as st

from src.prediction import (
    generate_pdf_report_bytes,
    predict_batch_dataframe,
    predict_single_job,
)
from src.ui_utils import (
    SAMPLE_JOB_ADS,
    get_cached_model_bundle,
    init_session_state,
    load_custom_css,
    render_disclaimer,
    render_page_header,
)

st.set_page_config(
    page_title="Job Scanner | RemoteGuard AI",
    page_icon="🛡️",
    layout="wide",
)

load_custom_css()
init_session_state()

render_page_header(
    "Job Advertisement Scanner & Screening Results",
    "Analyze individual job postings or upload a CSV batch using the trained Structured & Categorical Metadata + Calibrated Linear SVM pipeline and independent fraud rule engine.",
)

bundle, bundle_err = get_cached_model_bundle()
if bundle is None:
    st.error(
        f"Cannot run predictions because the trained model bundle failed to load: {bundle_err}"
    )
    st.info("Run `python -m src.train_model` in your terminal to train and save all model artifacts.")
    st.stop()

EMPLOYMENT_OPTIONS = ["Unspecified", "Full-time", "Part-time", "Contract", "Temporary", "Other"]
EXPERIENCE_OPTIONS = [
    "Unspecified",
    "Internship",
    "Entry level",
    "Associate",
    "Mid-Senior level",
    "Director",
    "Executive",
    "Not Applicable",
]
EDUCATION_OPTIONS = [
    "Unspecified",
    "High School or equivalent",
    "Some College Coursework Completed",
    "Vocational",
    "Associate Degree",
    "Bachelor's Degree",
    "Master's Degree",
    "Doctorate",
    "Professional",
]

FORM_KEYS = {
    "company_name": "form_company_name",
    "company_profile": "form_company_profile",
    "title": "form_title",
    "description": "form_description",
    "requirements": "form_requirements",
    "benefits": "form_benefits",
    "employment_type": "form_employment_type",
    "required_experience": "form_required_experience",
    "required_education": "form_required_education",
    "industry": "form_industry",
    "function": "form_function",
    "salary_range": "form_salary_range",
    "telecommuting": "form_telecommuting",
    "has_company_logo": "form_has_company_logo",
    "has_questions": "form_has_questions",
    "recruiter_email": "form_recruiter_email",
    "company_website": "form_company_website",
}


def _apply_sample_or_clear(sample_data):
    st.session_state[FORM_KEYS["company_name"]] = sample_data.get("company_name", "")
    st.session_state[FORM_KEYS["company_profile"]] = sample_data.get("company_profile", "")
    st.session_state[FORM_KEYS["title"]] = sample_data.get("title", "")
    st.session_state[FORM_KEYS["description"]] = sample_data.get("description", "")
    st.session_state[FORM_KEYS["requirements"]] = sample_data.get("requirements", "")
    st.session_state[FORM_KEYS["benefits"]] = sample_data.get("benefits", "")
    emp = sample_data.get("employment_type", "Unspecified")
    st.session_state[FORM_KEYS["employment_type"]] = emp if emp in EMPLOYMENT_OPTIONS else "Unspecified"
    exp = sample_data.get("required_experience", "Unspecified")
    st.session_state[FORM_KEYS["required_experience"]] = exp if exp in EXPERIENCE_OPTIONS else "Unspecified"
    edu = sample_data.get("required_education", "Unspecified")
    st.session_state[FORM_KEYS["required_education"]] = edu if edu in EDUCATION_OPTIONS else "Unspecified"
    st.session_state[FORM_KEYS["industry"]] = sample_data.get("industry", "")
    st.session_state[FORM_KEYS["function"]] = sample_data.get("function", "")
    st.session_state[FORM_KEYS["salary_range"]] = sample_data.get("salary_range", "")
    st.session_state[FORM_KEYS["telecommuting"]] = bool(sample_data.get("telecommuting", 0))
    st.session_state[FORM_KEYS["has_company_logo"]] = bool(sample_data.get("has_company_logo", 0))
    st.session_state[FORM_KEYS["has_questions"]] = bool(sample_data.get("has_questions", 0))
    st.session_state[FORM_KEYS["recruiter_email"]] = sample_data.get("recruiter_email", "")
    st.session_state[FORM_KEYS["company_website"]] = sample_data.get("company_website", "")


for key_name, state_key in FORM_KEYS.items():
    if state_key not in st.session_state:
        if key_name in {"telecommuting", "has_company_logo", "has_questions"}:
            st.session_state[state_key] = False
        elif key_name in {"employment_type", "required_experience", "required_education"}:
            st.session_state[state_key] = "Unspecified"
        else:
            st.session_state[state_key] = ""

tab_single, tab_batch, tab_history = st.tabs(
    ["Single Advertisement Scanner", "Batch CSV Screening", "Session History"]
)

def _run_and_store_scan(job_payload):
    """Execute the real prediction pipeline and store results in session state."""
    with st.spinner("Running structured/metadata feature extraction, calibrated Linear SVM, and rule audit..."):
        scan_result = predict_single_job(job_payload, bundle=bundle)
    st.session_state["latest_scan_input"] = job_payload
    st.session_state["latest_scan_result"] = scan_result

    # Store anonymized session history (do not persist recruiter_email in history table)
    st.session_state["scan_history"].insert(
        0,
        {
            "title": job_payload.get("title") or "(Untitled)",
            "company_name": job_payload.get("company_name") or "Unspecified",
            "predicted_category": scan_result["predicted_category"],
            "calibrated_probability_pct": scan_result["calibrated_probability_pct"],
            "decision_score": scan_result["decision_score"],
            "risk_level": scan_result["risk_level"],
            "warning_count": scan_result["warning_count"],
        },
    )


with tab_single:
    # One-click Inbuilt Demo Buttons
    st.caption("Quick Built-in Demo Presets (loads fields and runs the live Linear SVM pipeline):")
    qd1, qd2, qd3, qd4 = st.columns(4)
    sample_keys = [k for k in SAMPLE_JOB_ADS.keys() if SAMPLE_JOB_ADS[k]]
    with qd1:
        if st.button("Demo: Legitimate Job", use_container_width=True):
            payload = dict(SAMPLE_JOB_ADS[sample_keys[0]])
            _apply_sample_or_clear(payload)
            _run_and_store_scan(payload)
            st.rerun()
    with qd2:
        if st.button("Demo: Fraudulent Job", use_container_width=True):
            payload = dict(SAMPLE_JOB_ADS[sample_keys[1]])
            _apply_sample_or_clear(payload)
            _run_and_store_scan(payload)
            st.rerun()
    with qd3:
        if st.button("Demo: Borderline Job", use_container_width=True):
            payload = dict(SAMPLE_JOB_ADS[sample_keys[2]])
            _apply_sample_or_clear(payload)
            _run_and_store_scan(payload)
            st.rerun()
    with qd4:
        if st.button("Clear Inputs", use_container_width=True):
            _apply_sample_or_clear({})
            st.session_state["latest_scan_result"] = None
            st.session_state["latest_scan_input"] = None
            st.rerun()

    # Demonstration Sample Selector (load without auto-scanning)
    ctrl_col1, ctrl_col2 = st.columns([3.1, 0.9])
    with ctrl_col1:
        selected_sample = st.selectbox(
            "Or Load Demonstration Sample Into Form",
            options=list(SAMPLE_JOB_ADS.keys()),
            key="sample_selector",
        )
    with ctrl_col2:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        if st.button("Load Sample", use_container_width=True):
            if selected_sample in SAMPLE_JOB_ADS and SAMPLE_JOB_ADS[selected_sample]:
                _apply_sample_or_clear(SAMPLE_JOB_ADS[selected_sample])
                st.rerun()

    with st.form("job_scanner_form"):
        st.markdown("#### Advertisement Details")
        c1, c2 = st.columns(2)
        with c1:
            title = st.text_input("Job Title *", key=FORM_KEYS["title"], placeholder="e.g., Senior Data Engineer")
            company_name = st.text_input("Company Name", key=FORM_KEYS["company_name"], placeholder="e.g., Northstar Cloud Analytics Inc.")
            industry = st.text_input("Industry", key=FORM_KEYS["industry"], placeholder="e.g., Information Technology and Services")
            salary_range = st.text_input("Salary Range", key=FORM_KEYS["salary_range"], placeholder="e.g., 90000-120000")
            recruiter_email = st.text_input("Recruiter Email (optional)", key=FORM_KEYS["recruiter_email"], placeholder="e.g., talent@company.com")
            company_website = st.text_input("Company Website (optional)", key=FORM_KEYS["company_website"], placeholder="e.g., https://company.com")
        with c2:
            employment_type = st.selectbox("Employment Type", EMPLOYMENT_OPTIONS, key=FORM_KEYS["employment_type"])
            required_experience = st.selectbox("Experience Level", EXPERIENCE_OPTIONS, key=FORM_KEYS["required_experience"])
            required_education = st.selectbox("Education", EDUCATION_OPTIONS, key=FORM_KEYS["required_education"])
            function = st.text_input("Job Function", key=FORM_KEYS["function"], placeholder="e.g., Engineering, Administrative, Marketing")
            st.markdown("#### Structured Metadata Flags")
            f1, f2, f3 = st.columns(3)
            with f1:
                telecommuting = st.checkbox("Telecommuting / Remote", key=FORM_KEYS["telecommuting"])
            with f2:
                has_company_logo = st.checkbox("Company Logo Available", key=FORM_KEYS["has_company_logo"])
            with f3:
                has_questions = st.checkbox("Screening Questions", key=FORM_KEYS["has_questions"])

        company_profile = st.text_area("Company Profile", key=FORM_KEYS["company_profile"], height=90, placeholder="Background overview of the hiring organization...")
        description = st.text_area("Job Description *", key=FORM_KEYS["description"], height=140, placeholder="Responsibilities, duties, compensation terms, and application process...")
        rc1, rc2 = st.columns(2)
        with rc1:
            requirements = st.text_area("Requirements", key=FORM_KEYS["requirements"], height=100, placeholder="Required skills, qualifications, and experience...")
        with rc2:
            benefits = st.text_area("Benefits", key=FORM_KEYS["benefits"], height=100, placeholder="Compensation perks, insurance, leave policy...")

        submitted = st.form_submit_button("Analyze Job Advertisement", type="primary", use_container_width=True)

    if submitted:
        job_payload = {
            "company_name": company_name,
            "company_profile": company_profile,
            "title": title,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "employment_type": employment_type,
            "required_experience": required_experience,
            "required_education": required_education,
            "industry": industry,
            "function": function,
            "salary_range": salary_range,
            "telecommuting": int(telecommuting),
            "has_company_logo": int(has_company_logo),
            "has_questions": int(has_questions),
            "recruiter_email": recruiter_email,
            "company_website": company_website,
        }
        try:
            _run_and_store_scan(job_payload)
        except ValueError as val_err:
            st.warning(str(val_err))
        except Exception as exc:
            st.error(f"Prediction pipeline error: {exc}")

    # Render Prediction Results Section (Page 3)
    res = st.session_state.get("latest_scan_result")
    inp = st.session_state.get("latest_scan_input")
    if res and inp:
        st.divider()
        st.markdown("## Prediction Results")

        risk_level = res["risk_level"]
        badge_cls = {
            "Low Risk": "rg-badge-low",
            "Moderate Risk": "rg-badge-moderate",
            "High Risk": "rg-badge-high",
        }.get(risk_level, "rg-badge-primary")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f"""
                <div class="rg-card">
                    <div class="rg-card-title">ML Prediction</div>
                    <div class="rg-card-value" style="font-size:1.25rem;">{res['predicted_category']}</div>
                    <div class="rg-card-note"><span class="rg-badge {badge_cls}">{risk_level}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="rg-card">
                    <div class="rg-card-title">Calibrated Fraud Probability</div>
                    <div class="rg-card-value">{res['calibrated_probability_pct']:.2f}%</div>
                    <div class="rg-card-note">Sigmoid Platt-scaled probability</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""
                <div class="rg-card">
                    <div class="rg-card-title">SVM Decision Score</div>
                    <div class="rg-card-value">{res['decision_score']:+.4f}</div>
                    <div class="rg-card-note">Raw hyperplane margin (not a probability)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f"""
                <div class="rg-card">
                    <div class="rg-card-title">Classification Threshold</div>
                    <div class="rg-card-value">{res['classification_threshold']:.4f}</div>
                    <div class="rg-card-note">Validation F1-optimized cutoff | {res['processing_time_ms']} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Progress bar visual for calibrated probability
        st.caption(
            f"Calibrated Fraud Risk Score: **{res['calibrated_probability_pct']:.2f}%** "
            f"(Threshold: **{res['classification_threshold']*100:.2f}%**)"
        )
        st.progress(min(max(res["calibrated_probability"], 0.0), 1.0))

        # Decision Explanation & Indicators
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.markdown("#### Model Risk Drivers (Fraud-Leaning Features)")
            if res["suspicious_drivers"]:
                drivers_df = pd.DataFrame(res["suspicious_drivers"])
                st.dataframe(drivers_df, use_container_width=True, hide_index=True)
            else:
                st.info("No strong fraud-leaning structured or categorical metadata feature weights observed.")

        with exp_col2:
            st.markdown("#### Positive & Legitimate-Leaning Indicators")
            for pos in res["positive_indicators"]:
                st.markdown(f"- {pos}")
            if res["legitimate_drivers"]:
                st.dataframe(pd.DataFrame(res["legitimate_drivers"]), use_container_width=True, hide_index=True)

        # Independent Rule Engine Warnings (Separate from ML prediction)
        st.markdown("#### Independent Rule-Based Warning Indicators")
        st.caption(
            "These heuristic warnings operate independently of the Linear SVM classifier and do not override its statistical prediction."
        )
        if res["rule_warnings"]:
            for w in res["rule_warnings"]:
                st.markdown(
                    f"""
                    <div class="rg-warning-item severity-{w['severity']}">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="color:#F1F5F9;">{w['title']}</strong>
                            <span class="rg-badge rg-badge-{'high' if w['severity']=='High' else 'moderate' if w['severity']=='Moderate' else 'primary'}">{w['severity']} | {w['category']}</span>
                        </div>
                        <div style="color:#CBD5E1; font-size:0.9rem; margin-top:0.35rem;">{w['explanation']}</div>
                        <div style="color:#94A3B8; font-size:0.84rem; margin-top:0.3rem;">
                            <strong>Detected Indicator:</strong> <code>{w['detected_indicator']}</code>
                        </div>
                        <div style="color:#93BDF7; font-size:0.84rem; margin-top:0.2rem;">
                            <strong>Suggested Action:</strong> {w['suggested_action']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No rule-based payment, urgency, contact, or metadata warnings were triggered.")

        # Recommendations & Downloads
        st.markdown("#### Recommended Candidate Safety Checks")
        for rec in res["recommendations"]:
            st.markdown(f"- {rec}")

        dl1, dl2 = st.columns(2)
        with dl1:
            single_csv_df = pd.DataFrame(
                [
                    {
                        "title": inp.get("title", ""),
                        "company_name": inp.get("company_name", ""),
                        "predicted_category": res["predicted_category"],
                        "risk_level": res["risk_level"],
                        "calibrated_probability": res["calibrated_probability"],
                        "svm_decision_score": res["decision_score"],
                        "classification_threshold": res["classification_threshold"],
                        "warning_count": res["warning_count"],
                        "warnings": "; ".join(w["title"] for w in res["rule_warnings"]),
                    }
                ]
            )
            st.download_button(
                "Download Result as CSV",
                data=single_csv_df.to_csv(index=False).encode("utf-8"),
                file_name="remoteguard_scan_result.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            pdf_bytes = generate_pdf_report_bytes(inp, res)
            st.download_button(
                "Download Screening Report (PDF)",
                data=pdf_bytes,
                file_name="remoteguard_screening_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        render_disclaimer()

with tab_batch:
    st.markdown("#### Batch Job Advertisement CSV Screening")
    st.markdown(
        "Upload a CSV file containing EMSCAD-compatible columns (`title`, `company_profile`, "
        "`description`, `requirements`, `benefits`, `salary_range`, `has_company_logo`, "
        "`has_questions`, `telecommuting`), or run the built-in 3-posting demonstration batch."
    )

    demo_rows = [
        {"job_id": idx + 1, **SAMPLE_JOB_ADS[k]}
        for idx, k in enumerate(k for k in SAMPLE_JOB_ADS if SAMPLE_JOB_ADS[k])
    ]
    demo_batch_df = pd.DataFrame(demo_rows)
    bd1, bd2 = st.columns(2)
    with bd1:
        if st.button("Run Built-in Demo Batch (3 Postings)", use_container_width=True):
            with st.spinner("Screening built-in demonstration batch..."):
                st.session_state["batch_results"] = predict_batch_dataframe(demo_batch_df, bundle=bundle)
    with bd2:
        st.download_button(
            "Download Sample Batch CSV Template",
            data=demo_batch_df.to_csv(index=False).encode("utf-8"),
            file_name="remoteguard_demo_batch.csv",
            mime="text/csv",
            use_container_width=True,
        )

    uploaded_csv = st.file_uploader("Upload Job Postings CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            batch_df = pd.read_csv(uploaded_csv)
            st.write(f"Loaded **{len(batch_df):,}** rows and **{batch_df.shape[1]}** columns.")
            if st.button("Run Batch Screening", type="primary"):
                with st.spinner("Screening batch advertisements..."):
                    batch_results = predict_batch_dataframe(batch_df, bundle=bundle)
                st.session_state["batch_results"] = batch_results
        except Exception as exc:
            st.error(f"Failed to process uploaded CSV: {exc}")

    if "batch_results" in st.session_state and st.session_state["batch_results"] is not None:
        br = st.session_state["batch_results"]
        b1, b2, b3 = st.columns(3)
        b1.metric("Total Screened", f"{len(br):,}")
        b2.metric("Potentially Fraudulent", f"{int((br['predicted_label'] == 1).sum()):,}")
        b3.metric("Likely Legitimate", f"{int((br['predicted_label'] == 0).sum()):,}")
        st.dataframe(br, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Batch Results CSV",
            data=br.to_csv(index=False).encode("utf-8"),
            file_name="remoteguard_batch_results.csv",
            mime="text/csv",
        )

with tab_history:
    st.markdown("#### Session Analysis History")
    history = st.session_state.get("scan_history", [])
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    else:
        st.info("No advertisements scanned in this session yet.")

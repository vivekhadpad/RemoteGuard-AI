"""
Shared UI helpers, CSS loader, sample job postings, and cached resource
loaders for the RemoteGuard AI Streamlit application.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from src.prediction import ModelBundle, load_model_bundle

ROOT_DIR = Path(__file__).resolve().parent.parent

SAMPLE_JOB_ADS: Dict[str, Dict[str, Any]] = {
    "Select a sample advertisement...": {},
    "Legitimate Sample: Senior Data Engineer (Tech Corp)": {
        "company_name": "Northstar Cloud Analytics Inc.",
        "company_profile": (
            "Northstar Cloud Analytics builds enterprise data-warehousing and observability "
            "software for healthcare and logistics teams across North America and Europe. "
            "Founded in 2016 with offices in Austin and Toronto, we employ over 220 engineers."
        ),
        "title": "Senior Data Engineer",
        "description": (
            "We are looking for an experienced Senior Data Engineer to design, build, and "
            "maintain reliable ETL pipelines processing event streams and batch datasets. "
            "You will collaborate closely with analytics engineers, product managers, and "
            "security teams to enforce schema governance, data quality testing, and cost optimization."
        ),
        "requirements": (
            "Bachelor's degree in Computer Science or equivalent practical experience. "
            "4+ years with Python, SQL, Apache Airflow, and cloud data warehouses such as "
            "Snowflake or BigQuery. Strong understanding of CI/CD and automated testing."
        ),
        "benefits": (
            "Comprehensive medical and dental insurance, 401(k) employer match, annual "
            "learning stipend, paid parental leave, and flexible hybrid work policy."
        ),
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Information Technology and Services",
        "salary_range": "125000-150000",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
        "recruiter_email": "talent@northstarcloud.io",
        "company_website": "https://northstarcloud.io",
    },
    "Fraudulent Sample: Remote Data Entry Clerk (Advance Fee & Webmail)": {
        "company_name": "",
        "company_profile": "",
        "title": "Urgent Remote Data Entry Clerk - Earn $4500/Week From Home",
        "description": (
            "URGENT HIRING! Immediate start available for remote data entry and payment "
            "processing assistants. No experience needed! Earn up to $4500 per week working "
            "2 hours a day from home. Limited slots remaining — apply immediately! "
            "Selected applicants must pay a refundable $95 registration fee and equipment "
            "deposit via wire transfer or Zelle for starter kit software setup before onboarding. "
            "Send your full name and bank details to hr.fastcareers2026@gmail.com or message "
            "us on Telegram to start today."
        ),
        "requirements": "Must have a smartphone or laptop and be ready for immediate start.",
        "benefits": "Guaranteed income, quick cash payouts, flexible hours.",
        "employment_type": "Part-time",
        "required_experience": "Not Applicable",
        "required_education": "Unspecified",
        "industry": "Unspecified",
        "salary_range": "180000-230000",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
        "recruiter_email": "hr.fastcareers2026@gmail.com",
        "company_website": "http://fast-remote-careers-portal.xyz",
    },
    "Borderline Sample: Freelance Content Moderator (Sparse Metadata)": {
        "company_name": "BrightLine Digital Solutions",
        "company_profile": "Digital marketing agency supporting e-commerce clients.",
        "title": "Remote Content & Listing Moderator",
        "description": (
            "Review online product listings, categorize items, and flag policy violations "
            "for partner storefronts. Flexible schedule with weekly task quotas. Training "
            "guide provided after onboarding call. Apply now as positions fill quickly."
        ),
        "requirements": "Strong written English and reliable broadband internet connection.",
        "benefits": "Flexible remote schedule.",
        "employment_type": "Contract",
        "required_experience": "Entry level",
        "required_education": "High School or equivalent",
        "industry": "Marketing and Advertising",
        "salary_range": "",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 1,
        "recruiter_email": "recruiting.brightline@outlook.com",
        "company_website": "",
    },
}


def load_custom_css() -> None:
    """Inject assets/style.css into the active Streamlit page."""
    css_path = ROOT_DIR / "assets" / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise header banner."""
    st.markdown(
        f"""
        <div class="rg-page-header">
            <div class="rg-page-title">{title}</div>
            <div class="rg-page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render the responsible screening disclaimer."""
    st.markdown(
        """
        <div class="rg-disclaimer">
            <strong>Screening Disclaimer:</strong> RemoteGuard AI is a preliminary machine-learning
            and rule-based screening tool. It estimates statistical similarity to documented
            fraudulent and legitimate job advertisements in EMSCAD; it does <strong>not</strong>
            guarantee employment legitimacy or verify corporate registration.
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle() -> Tuple[Optional[ModelBundle], Optional[str]]:
    """Load and cache the saved model bundle, returning (bundle, error_message)."""
    try:
        bundle = load_model_bundle(ROOT_DIR / "models")
        return bundle, None
    except Exception as exc:
        return None, str(exc)


def load_metrics_json() -> Optional[Dict[str, Any]]:
    """Load saved evaluation metrics from reports/model_metrics.json."""
    metrics_path = ROOT_DIR / "reports" / "model_metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def init_session_state() -> None:
    """Ensure session keys exist for scan results and scan history."""
    if "latest_scan_input" not in st.session_state:
        st.session_state["latest_scan_input"] = None
    if "latest_scan_result" not in st.session_state:
        st.session_state["latest_scan_result"] = None
    if "scan_history" not in st.session_state:
        st.session_state["scan_history"] = []

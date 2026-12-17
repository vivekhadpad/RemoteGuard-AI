"""Functional and integration tests for model loading, prediction, batch CSV, and PDF report."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.prediction import (
    generate_pdf_report_bytes,
    load_model_bundle,
    predict_batch_dataframe,
    predict_single_job,
)


def test_model_bundle_loads_cleanly():
    bundle = load_model_bundle()
    assert 0.0 < bundle.threshold < 1.0
    assert bundle.linear_svm is not None
    assert bundle.calibrated_model is not None


def test_missing_model_directory_raises_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_model_bundle(tmp_path)


def test_empty_or_short_input_rejected():
    with pytest.raises(ValueError):
        predict_single_job({"title": "", "description": ""})
    with pytest.raises(ValueError):
        predict_single_job({"title": "Hi", "description": "Short"})


def test_legitimate_and_fraudulent_sample_scoring():
    bundle = load_model_bundle()

    legit_ad = {
        "company_name": "Northstar Cloud Analytics Inc.",
        "company_profile": (
            "Northstar Cloud Analytics builds enterprise data-warehousing software "
            "for healthcare teams across North America."
        ),
        "title": "Senior Data Engineer",
        "description": (
            "Design, build, and maintain reliable ETL pipelines using Python, SQL, "
            "and Apache Airflow with automated schema validation and CI/CD."
        ),
        "requirements": "4+ years Python, SQL, Snowflake, and software engineering.",
        "benefits": "Medical insurance, 401k match, paid parental leave.",
        "salary_range": "125000-150000",
        "has_company_logo": 1,
        "has_questions": 1,
        "telecommuting": 0,
        "recruiter_email": "talent@northstarcloud.io",
        "company_website": "https://northstarcloud.io",
    }

    fraud_ad = {
        "company_name": "",
        "company_profile": "",
        "title": "Urgent Remote Data Entry Clerk - Earn $4500/Week",
        "description": (
            "URGENT HIRING! Immediate start! No experience needed. Earn up to $4500 per week. "
            "Pay a refundable $95 registration fee and equipment deposit via wire transfer or Zelle. "
            "Send bank details to hr.fast2026@gmail.com or message on Telegram."
        ),
        "requirements": "",
        "benefits": "Quick cash payouts",
        "salary_range": "180000-230000",
        "has_company_logo": 0,
        "has_questions": 0,
        "telecommuting": 1,
        "recruiter_email": "hr.fast2026@gmail.com",
        "company_website": "http://fast-careers.xyz",
    }

    res_legit = predict_single_job(legit_ad, bundle=bundle)
    res_fraud = predict_single_job(fraud_ad, bundle=bundle)

    for res in (res_legit, res_fraud):
        assert res["predicted_category"] in {"Likely Legitimate", "Potentially Fraudulent"}
        assert 0.0 <= res["calibrated_probability"] <= 1.0
        assert res["risk_level"] in {"Low Risk", "Moderate Risk", "High Risk"}
        assert isinstance(res["decision_score"], float)

    # Without forcing exact predictions, genuine statistical model should assign higher fraud prob to obvious scam
    assert res_fraud["calibrated_probability"] > res_legit["calibrated_probability"]
    assert res_fraud["warning_count"] >= 4


def test_long_description_and_special_characters_prediction():
    long_desc = ("Develop enterprise cloud telemetry APIs and write unit tests. " * 200) + " ★ €5000 bonus!"
    res = predict_single_job(
        {
            "title": "Cloud Software Engineer",
            "description": long_desc,
            "requirements": "Python and Docker",
            "has_company_logo": 1,
        }
    )
    assert 0.0 <= res["calibrated_probability"] <= 1.0


def test_batch_csv_prediction_and_pdf_report():
    batch_df = pd.DataFrame(
        [
            {
                "job_id": 101,
                "title": "Backend Engineer",
                "company_profile": "Established SaaS vendor in Seattle.",
                "description": "Build Go and Python microservices with PostgreSQL.",
                "requirements": "BS Computer Science, 3 years experience.",
                "has_company_logo": 1,
                "has_questions": 1,
                "telecommuting": 0,
            },
            {
                "job_id": 102,
                "title": "Urgent Payroll Assistant",
                "company_profile": "",
                "description": "Pay $100 registration fee via Western Union. Contact jobs@gmail.com.",
                "requirements": "",
                "has_company_logo": 0,
                "has_questions": 0,
                "telecommuting": 1,
            },
        ]
    )
    out = predict_batch_dataframe(batch_df)
    assert len(out) == 2
    assert list(out["advertisement_id"]) == [101, 102]
    assert "predicted_category" in out.columns
    assert "calibrated_probability" in out.columns
    assert "warning_indicators" in out.columns

    # Test PDF generation
    single_res = predict_single_job(batch_df.iloc[1].to_dict())
    pdf_bytes = generate_pdf_report_bytes(batch_df.iloc[1].to_dict(), single_res)
    assert pdf_bytes.startswith(b"%PDF")

"""Unit tests for dataset loading and text preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import EXPECTED_COLUMNS, load_dataset, summarize_dataset
from src.preprocessing import (
    clean_html_and_noise,
    coerce_binary,
    preprocess_dataframe,
    preprocess_record,
    safe_str,
)


def test_dataset_loading_and_schema():
    df = load_dataset()
    assert len(df) == 17880
    for col in EXPECTED_COLUMNS:
        assert col in df.columns
    summary = summarize_dataset(df)
    assert summary["legitimate_records"] == 17014
    assert summary["fraudulent_records"] == 866


def test_missing_value_handling():
    assert safe_str(None) == ""
    assert safe_str(float("nan")) == ""
    assert safe_str("nan") == ""
    assert coerce_binary(None) == 0
    assert coerce_binary("Yes") == 1
    assert coerce_binary(1) == 1

    rec = preprocess_record({"title": None, "description": float("nan")})
    assert rec["title"] == ""
    assert rec["description"] == ""
    assert rec["employment_type"] == "Unspecified"
    assert rec["combined_text"] == ""


def test_html_cleaning_and_fraud_token_preservation():
    raw = "<p>Urgent! Pay $95 <b>registration fee</b> via hr@gmail.com &amp; start today.</p>"
    cleaned = clean_html_and_noise(raw)
    assert "<p>" not in cleaned
    assert "<b>" not in cleaned
    assert "$95" in cleaned
    assert "registration fee" in cleaned
    assert "hr@gmail.com" in cleaned
    assert "& start" in cleaned


def test_special_characters_and_long_descriptions():
    long_text = "Python engineer data pipeline " * 600
    special = "Salary: €4,500/month — ₹80,000 bonus ★☆✓ @company"
    rec = preprocess_record({"title": "Engineer", "description": f"{long_text} {special}"})
    assert len(rec["description"]) > 5000
    assert "€4,500" in rec["description"]
    assert "python engineer" in rec["combined_text"]


def test_dataframe_and_record_preprocessing_consistency():
    sample = {
        "job_id": 999,
        "title": "Data Analyst",
        "company_profile": "<p>Analytics firm</p>",
        "description": "Build SQL dashboards and reports.",
        "requirements": "SQL and Python",
        "benefits": "Health insurance",
        "salary_range": "70000-90000",
        "telecommuting": 1,
        "has_company_logo": 1,
        "has_questions": 0,
    }
    rec = preprocess_record(sample)
    df_proc = preprocess_dataframe(pd.DataFrame([sample])).iloc[0]
    assert rec["combined_text"] == df_proc["combined_text"]
    assert rec["telecommuting"] == df_proc["telecommuting"]
    assert rec["has_company_logo"] == df_proc["has_company_logo"]

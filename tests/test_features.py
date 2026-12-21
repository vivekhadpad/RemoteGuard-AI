"""Unit tests for One-Hot categorical metadata and 9 structured feature engineering."""

import pandas as pd

from src.feature_engineering import (
    CATEGORICAL_FEATURE_COLUMNS,
    STRUCTURED_FEATURE_NAMES,
    extract_structured_features_dict,
    fit_feature_transformers,
    transform_features,
)
from src.preprocessing import preprocess_dataframe, preprocess_record


def test_nine_structured_features_extraction():
    raw = {
        "title": "Urgent Remote Data Entry",
        "company_profile": "",
        "description": (
            "Immediate start! Pay $50 registration fee via Wire Transfer. "
            "Contact hiring@gmail.com or message on Telegram."
        ),
        "requirements": "Basic typing skills",
        "benefits": "",
        "salary_range": "50000-80000",
        "has_company_logo": 0,
        "has_questions": 1,
        "telecommuting": 1,
    }
    proc = preprocess_record(raw)
    feats = extract_structured_features_dict(proc)

    assert list(feats.keys()) == STRUCTURED_FEATURE_NAMES
    assert len(feats) == 9
    assert feats["has_company_logo"] == 0.0
    assert feats["has_questions"] == 1.0
    assert feats["telecommuting"] == 1.0
    assert feats["has_salary"] == 1.0
    assert feats["has_requirements"] == 1.0
    assert feats["desc_length"] == float(len(proc["description"]))
    assert feats["has_suspicious_contact"] == 1.0
    assert feats["has_fee_pattern"] == 1.0
    assert feats["has_urgency_pattern"] == 1.0


def test_categorical_and_structured_fusion_pipeline():
    samples = [
        {"title": "Software Engineer", "description": "Develop backend APIs in Python and SQL.", "requirements": "BS CS", "has_company_logo": 1, "employment_type": "Full-time", "required_experience": "Mid-Senior level", "required_education": "Bachelor's Degree", "industry": "Information Technology", "function": "Engineering"},
        {"title": "Data Scientist", "description": "Build predictive ML models with scikit-learn.", "requirements": "MS DS", "has_company_logo": 1, "employment_type": "Full-time", "required_experience": "Mid-Senior level", "required_education": "Master's Degree", "industry": "Information Technology", "function": "Information Technology"},
        {"title": "Urgent Work From Home", "description": "Pay registration fee $50 via Western Union immediately.", "requirements": "", "has_company_logo": 0, "employment_type": "Part-time", "required_experience": "Not Applicable", "required_education": "Unspecified", "industry": "Unspecified", "function": "Administrative"},
        {"title": "Remote Clerk", "description": "Immediate start earn $3000 per week contact hr@gmail.com", "requirements": "", "has_company_logo": 0, "employment_type": "Part-time", "required_experience": "Entry level", "required_education": "Unspecified", "industry": "Accounting", "function": "Administrative"},
        {"title": "Product Analyst", "description": "Analyze user retention cohorts and dashboards.", "requirements": "SQL", "has_company_logo": 1, "employment_type": "Full-time", "required_experience": "Associate", "required_education": "Bachelor's Degree", "industry": "Marketing", "function": "Product Management"},
        {"title": "Quick Cash Opportunity", "description": "Upfront deposit needed for starter kit equipment.", "requirements": "", "has_company_logo": 0, "employment_type": "Contract", "required_experience": "Not Applicable", "required_education": "Unspecified", "industry": "Unspecified", "function": "Other"},
    ]
    df = preprocess_dataframe(pd.DataFrame(samples))
    cat_encoder, scaler, fused = fit_feature_transformers(df)

    n_cat = len(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURE_COLUMNS))
    assert fused.shape[0] == len(samples)
    assert fused.shape[1] == n_cat + 9

    transformed = transform_features(df, cat_encoder, scaler)
    assert transformed.shape == fused.shape

    # Unseen category values should be safely ignored
    unseen_df = preprocess_dataframe(pd.DataFrame([
        {"title": "New Role", "description": "Some role description here.", "employment_type": "Seasonal", "industry": "Space Travel", "function": "Astronaut"}
    ]))
    unseen_X = transform_features(unseen_df, cat_encoder, scaler)
    assert unseen_X.shape == (1, fused.shape[1])

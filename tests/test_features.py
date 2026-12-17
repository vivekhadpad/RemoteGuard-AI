"""Unit tests for TF-IDF and 9 structured feature engineering."""

from __future__ import annotations

import pandas as pd

from src.feature_engineering import (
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


def test_tfidf_and_sparse_fusion_pipeline():
    samples = [
        {"title": "Software Engineer", "description": "Develop backend APIs in Python and SQL.", "requirements": "BS CS", "has_company_logo": 1},
        {"title": "Data Scientist", "description": "Build predictive ML models with scikit-learn.", "requirements": "MS DS", "has_company_logo": 1},
        {"title": "Urgent Work From Home", "description": "Pay registration fee $50 via Western Union immediately.", "requirements": "", "has_company_logo": 0},
        {"title": "Remote Clerk", "description": "Immediate start earn $3000 per week contact hr@gmail.com", "requirements": "", "has_company_logo": 0},
        {"title": "Product Analyst", "description": "Analyze user retention cohorts and dashboards.", "requirements": "SQL", "has_company_logo": 1},
        {"title": "Quick Cash Opportunity", "description": "Upfront deposit needed for starter kit equipment.", "requirements": "", "has_company_logo": 0},
    ]
    df = preprocess_dataframe(pd.DataFrame(samples))
    # Lower min_df for tiny synthetic unit test
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import MaxAbsScaler
    from scipy.sparse import csr_matrix, hstack
    from src.feature_engineering import extract_structured_features_df

    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1)
    scaler = MaxAbsScaler()

    Xw = word_vec.fit_transform(df["combined_text"])
    Xc = char_vec.fit_transform(df["combined_text"])
    Xs = csr_matrix(scaler.fit_transform(extract_structured_features_df(df)))
    fused = hstack([Xw, Xc, Xs], format="csr")

    assert fused.shape[0] == len(samples)
    assert fused.shape[1] == Xw.shape[1] + Xc.shape[1] + 9

    transformed = transform_features(df, word_vec, char_vec, scaler)
    assert transformed.shape == fused.shape

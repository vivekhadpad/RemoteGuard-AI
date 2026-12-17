"""
Feature engineering module for RemoteGuard AI.

Implements:
A. Word-level TF-IDF (unigrams & bigrams, sublinear TF).
B. Character-level TF-IDF (subword/spelling variations).
C. Nine structured domain features scaled with MaxAbsScaler and fused
   into a unified sparse feature matrix via scipy.sparse.hstack.

The exact same feature extraction logic is used during training and prediction.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler

from src.preprocessing import coerce_binary, safe_str

STRUCTURED_FEATURE_NAMES: List[str] = [
    "has_company_logo",
    "has_questions",
    "telecommuting",
    "has_salary",
    "has_requirements",
    "desc_length",
    "has_suspicious_contact",
    "has_fee_pattern",
    "has_urgency_pattern",
]

SUSPICIOUS_CONTACT_RE = re.compile(
    r"(?:"
    r"[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|aol|protonmail|proton|mail|yandex|gmx|icloud)\.[a-z]{2,}"
    r"|\b(?:gmail|yahoo|hotmail|outlook|protonmail)\b"
    r"|\b(?:whatsapp|telegram|signal|viber|kik|google\s*hangouts|wechat)\b"
    r"|\b(?:text\s+me|dm\s+me|message\s+on\s+telegram|contact\s+via\s+whatsapp|add\s+on\s+skype)\b"
    r")",
    re.IGNORECASE,
)

FEE_PATTERN_RE = re.compile(
    r"(?:"
    r"\b(?:registration|processing|application|background\s*check|training|certification|onboarding|security|starter\s*kit)\s*(?:fee|fees|charge|charges|deposit|payment|cost)\b"
    r"|\b(?:upfront|advance)\s*(?:fee|payment|deposit|cost|charge)\b"
    r"|\b(?:equipment|laptop|software)\s*(?:deposit|fee|reimbursement|purchase\s+from\s+our\s+vendor)\b"
    r"|\b(?:pay\s+for\s+training|refundable\s+deposit|wire\s+transfer|western\s+union|moneygram|gift\s*card|bitcoin|crypto\s*wallet|cash\s*app|zelle|venmo)\b"
    r"|\b(?:send\s+money|bank\s+account\s+details\s+for\s+verification|check\s+cashing)\b"
    r")",
    re.IGNORECASE,
)

URGENCY_PATTERN_RE = re.compile(
    r"(?:"
    r"\b(?:urgent(?:ly)?\s*(?:hiring|needed|required|apply)?|immediate\s*(?:start|hire|opening|interview|response)|hiring\s*(?:today|immediately|now)|apply\s*(?:now|today|immediately|asap)|limited\s*(?:slots|positions|spots|time)|act\s*(?:fast|now|immediately)|hurry)\b"
    r"|\b(?:no\s+experience\s*(?:needed|required|necessary)|earn\s*(?:up\s+to\s*)?[$£€₹]\s*\d+[\d,]*(?:\s*(?:per|a|/)\s*(?:day|week|hr|hour))|quick\s*(?:cash|money)|guaranteed\s*(?:income|pay|earnings)|make\s+money\s+from\s+home)\b"
    r")",
    re.IGNORECASE,
)


def _check_has_salary(salary_range: Any) -> int:
    s = safe_str(salary_range).lower()
    if not s or s in {"unspecified", "nan", "none", "n/a", "0-0"}:
        return 0
    return 1


def _check_has_requirements(requirements: Any) -> int:
    s = safe_str(requirements)
    return 1 if len(s) > 0 else 0


def _combine_contact_search_text(record: Dict[str, Any] | pd.Series) -> str:
    fields = [
        safe_str(record.get("title", "")),
        safe_str(record.get("company_profile", "")),
        safe_str(record.get("description", "")),
        safe_str(record.get("requirements", "")),
        safe_str(record.get("benefits", "")),
        safe_str(record.get("recruiter_email", "")),
    ]
    return " ".join(f for f in fields if f)


def extract_structured_features_for_record(record: Dict[str, Any] | pd.Series) -> List[float]:
    """
    Compute the 9 structured features for a single preprocessed job record.
    Order matches STRUCTURED_FEATURE_NAMES.
    """
    has_company_logo = coerce_binary(record.get("has_company_logo", 0))
    has_questions = coerce_binary(record.get("has_questions", 0))
    telecommuting = coerce_binary(record.get("telecommuting", 0))
    has_salary = _check_has_salary(record.get("salary_range", ""))
    has_requirements = _check_has_requirements(record.get("requirements", ""))
    desc_length = float(len(safe_str(record.get("description", ""))))

    search_text = _combine_contact_search_text(record)
    has_suspicious_contact = 1 if SUSPICIOUS_CONTACT_RE.search(search_text) else 0
    has_fee_pattern = 1 if FEE_PATTERN_RE.search(search_text) else 0
    has_urgency_pattern = 1 if URGENCY_PATTERN_RE.search(search_text) else 0

    return [
        float(has_company_logo),
        float(has_questions),
        float(telecommuting),
        float(has_salary),
        float(has_requirements),
        float(desc_length),
        float(has_suspicious_contact),
        float(has_fee_pattern),
        float(has_urgency_pattern),
    ]


def extract_structured_features_df(df: pd.DataFrame) -> np.ndarray:
    """Extract the (N, 9) structured feature matrix from a preprocessed DataFrame."""
    rows = [extract_structured_features_for_record(row) for _, row in df.iterrows()]
    if not rows:
        return np.empty((0, len(STRUCTURED_FEATURE_NAMES)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def extract_structured_features_dict(record: Dict[str, Any]) -> Dict[str, float]:
    """Return a named dictionary of the 9 structured features for UI inspection."""
    values = extract_structured_features_for_record(record)
    return dict(zip(STRUCTURED_FEATURE_NAMES, values))


def create_word_tfidf() -> TfidfVectorizer:
    """Create configured Word-level TF-IDF vectorizer (unigrams + bigrams)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=25000,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )


def create_char_tfidf() -> TfidfVectorizer:
    """Create configured Character-level TF-IDF vectorizer (3-4 char n-grams)."""
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 4),
        max_features=20000,
        min_df=5,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )


def create_structured_scaler() -> MaxAbsScaler:
    """Create MaxAbsScaler for sparse-compatible scaling of structured features."""
    return MaxAbsScaler()


def fit_feature_transformers(
    train_df: pd.DataFrame,
) -> Tuple[TfidfVectorizer, TfidfVectorizer, MaxAbsScaler, csr_matrix]:
    """
    Fit Word TF-IDF, Char TF-IDF, and MaxAbsScaler strictly on training data,
    returning the fitted transformers and fused training feature matrix.
    """
    texts = train_df["combined_text"].fillna("").tolist()

    word_tfidf = create_word_tfidf()
    X_word = word_tfidf.fit_transform(texts)

    char_tfidf = create_char_tfidf()
    X_char = char_tfidf.fit_transform(texts)

    structured_raw = extract_structured_features_df(train_df)
    scaler = create_structured_scaler()
    X_struct = csr_matrix(scaler.fit_transform(structured_raw), dtype=np.float32)

    X_fused = hstack([X_word, X_char, X_struct], format="csr")
    return word_tfidf, char_tfidf, scaler, X_fused


def transform_features(
    df: pd.DataFrame,
    word_tfidf: TfidfVectorizer,
    char_tfidf: TfidfVectorizer,
    scaler: MaxAbsScaler,
) -> csr_matrix:
    """Transform validation, test, or inference data using fitted transformers."""
    texts = df["combined_text"].fillna("").tolist()
    X_word = word_tfidf.transform(texts)
    X_char = char_tfidf.transform(texts)

    structured_raw = extract_structured_features_df(df)
    X_struct = csr_matrix(scaler.transform(structured_raw), dtype=np.float32)

    return hstack([X_word, X_char, X_struct], format="csr")

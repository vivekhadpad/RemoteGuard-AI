"""
Text cleaning and data preprocessing module for RemoteGuard AI.

Provides identical preprocessing transformations for both training data
(Pandas DataFrames) and inference inputs (single job dicts or batch CSVs).
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, Iterable, List
import pandas as pd

IDENTIFIER_COLUMNS = ["job_id"]

TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

CATEGORICAL_COLUMNS = [
    "location",
    "department",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

BINARY_COLUMNS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
]

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Preserve letters, digits, basic punctuation, currency symbols, @, ., /, -, _
NOISE_CHAR_RE = re.compile(r"[^\w\s.,!?$£€₹@#%&*+\-/():;'\"]+")


def safe_str(value: Any) -> str:
    """Convert missing/NaN/None values safely into clean strings."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def coerce_binary(value: Any) -> int:
    """Convert boolean, numeric, or string flag into 0 or 1."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        try:
            if pd.isna(value):
                return 0
        except (TypeError, ValueError):
            pass
        return 1 if float(value) > 0 else 0
    s = str(value).strip().lower()
    return 1 if s in {"1", "true", "yes", "y", "available", "present"} else 0


def clean_html_and_noise(text: Any) -> str:
    """
    Strip HTML tags, unescape entities, and normalize whitespace while
    preserving fraud-relevant tokens (currency, emails, URLs, urgency markers).
    """
    raw = safe_str(text)
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    no_html = HTML_TAG_RE.sub(" ", unescaped)
    no_ctrl = CONTROL_CHAR_RE.sub(" ", no_html)
    cleaned = NOISE_CHAR_RE.sub(" ", no_ctrl)
    normalized = WHITESPACE_RE.sub(" ", cleaned).strip()
    return normalized


def normalize_for_tfidf(text: Any) -> str:
    """Lowercase and normalize cleaned text for TF-IDF vectorization."""
    cleaned = clean_html_and_noise(text)
    return cleaned.lower()


def build_combined_text(record: Dict[str, Any] | pd.Series) -> str:
    """
    Combine the five core text fields:
    title, company_profile, description, requirements, benefits.
    """
    parts: List[str] = []
    for col in TEXT_COLUMNS:
        val = normalize_for_tfidf(record.get(col, ""))
        if val:
            parts.append(val)
    return " ".join(parts).strip()


def preprocess_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Preprocess a single job advertisement dictionary for inference.
    Drops identifier fields from features and normalizes text/categoricals.
    """
    processed: Dict[str, Any] = {}

    for col in TEXT_COLUMNS:
        raw_val = safe_str(record.get(col, ""))
        processed[f"raw_{col}"] = raw_val
        processed[col] = clean_html_and_noise(raw_val)

    for col in CATEGORICAL_COLUMNS:
        val = clean_html_and_noise(record.get(col, ""))
        processed[col] = val if val else "Unspecified"

    processed["salary_range"] = safe_str(record.get("salary_range", ""))
    processed["recruiter_email"] = safe_str(record.get("recruiter_email", ""))
    processed["company_website"] = safe_str(record.get("company_website", ""))
    processed["company_name"] = safe_str(record.get("company_name", ""))

    for col in BINARY_COLUMNS:
        processed[col] = coerce_binary(record.get(col, 0))

    processed["combined_text"] = build_combined_text(processed)
    return processed


def preprocess_dataframe(df: pd.DataFrame, drop_exact_duplicates: bool = False) -> pd.DataFrame:
    """
    Preprocess the EMSCAD or batch DataFrame consistently with single-record inference.
    Identifier columns (e.g., job_id) are preserved separately if needed for reporting
    but excluded from feature fields.
    """
    work_df = df.copy()
    if drop_exact_duplicates:
        work_df = work_df.drop_duplicates().reset_index(drop=True)

    for col in TEXT_COLUMNS:
        if col not in work_df.columns:
            work_df[col] = ""
        work_df[f"raw_{col}"] = work_df[col].apply(safe_str)
        work_df[col] = work_df[f"raw_{col}"].apply(clean_html_and_noise)

    for col in CATEGORICAL_COLUMNS:
        if col not in work_df.columns:
            work_df[col] = "Unspecified"
        else:
            work_df[col] = work_df[col].apply(
                lambda x: clean_html_and_noise(x) or "Unspecified"
            )

    if "salary_range" not in work_df.columns:
        work_df["salary_range"] = ""
    else:
        work_df["salary_range"] = work_df["salary_range"].apply(safe_str)

    for optional_col in ["recruiter_email", "company_website", "company_name"]:
        if optional_col not in work_df.columns:
            work_df[optional_col] = ""
        else:
            work_df[optional_col] = work_df[optional_col].apply(safe_str)

    for col in BINARY_COLUMNS:
        if col not in work_df.columns:
            work_df[col] = 0
        else:
            work_df[col] = work_df[col].apply(coerce_binary)

    work_df["combined_text"] = (
        work_df["title"].str.lower()
        + " "
        + work_df["company_profile"].str.lower()
        + " "
        + work_df["description"].str.lower()
        + " "
        + work_df["requirements"].str.lower()
        + " "
        + work_df["benefits"].str.lower()
    ).str.replace(WHITESPACE_RE, " ", regex=True).str.strip()

    return work_df


def get_feature_input_columns() -> List[str]:
    """Return columns used by downstream feature extraction (excludes identifiers/target)."""
    return TEXT_COLUMNS + CATEGORICAL_COLUMNS + BINARY_COLUMNS + ["salary_range", "combined_text"]

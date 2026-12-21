# Data cleaning and preprocessing functions for RemoteGuard AI
# Both training and prediction call these exact same functions.

import html
import re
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

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
NOISE_CHAR_PATTERN = re.compile(r"[^\w\s.,!?$£€₹@#%&*+\-/():;'\"]+")


def safe_str(value):
    # Convert None or NaN values into an empty string
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    if text.lower() in ("nan", "none", "null"):
        return ""
    return text


def coerce_binary(value):
    # Turn True/False, 1/0, or Yes/No into 1 or 0
    if value is None:
        return 0
    if isinstance(value, bool):
        if value:
            return 1
        return 0
    if isinstance(value, (int, float)):
        try:
            if pd.isna(value):
                return 0
        except Exception:
            pass
        if float(value) > 0:
            return 1
        return 0

    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "available", "present"):
        return 1
    return 0


def clean_html_and_noise(text):
    # Remove HTML tags and extra spaces, keep currency/email/urgency words
    raw = safe_str(text)
    if raw == "":
        return ""

    text_step1 = html.unescape(raw)
    text_step2 = HTML_TAG_PATTERN.sub(" ", text_step1)
    text_step3 = CONTROL_CHAR_PATTERN.sub(" ", text_step2)
    text_step4 = NOISE_CHAR_PATTERN.sub(" ", text_step3)
    cleaned = WHITESPACE_PATTERN.sub(" ", text_step4).strip()
    return cleaned


def clean_categorical_value(value):
    cleaned = clean_html_and_noise(value)
    if cleaned == "":
        return "Unspecified"
    return cleaned


def preprocess_record(record):
    # Clean one job posting dictionary for prediction
    processed = {}

    for col in TEXT_COLUMNS:
        raw_val = safe_str(record.get(col, ""))
        processed["raw_" + col] = raw_val
        processed[col] = clean_html_and_noise(raw_val)

    for col in CATEGORICAL_COLUMNS:
        processed[col] = clean_categorical_value(record.get(col, ""))

    processed["salary_range"] = safe_str(record.get("salary_range", ""))
    processed["recruiter_email"] = safe_str(record.get("recruiter_email", ""))
    processed["company_website"] = safe_str(record.get("company_website", ""))
    processed["company_name"] = safe_str(record.get("company_name", ""))

    for col in BINARY_COLUMNS:
        processed[col] = coerce_binary(record.get(col, 0))

    return processed


def preprocess_dataframe(df, drop_exact_duplicates=False):
    # Clean all rows of a Pandas DataFrame
    work_df = df.copy()
    if drop_exact_duplicates:
        work_df = work_df.drop_duplicates().reset_index(drop=True)

    for col in TEXT_COLUMNS:
        if col not in work_df.columns:
            work_df[col] = ""
        work_df["raw_" + col] = work_df[col].apply(safe_str)
        work_df[col] = work_df["raw_" + col].apply(clean_html_and_noise)

    for col in CATEGORICAL_COLUMNS:
        if col not in work_df.columns:
            work_df[col] = "Unspecified"
        else:
            work_df[col] = work_df[col].apply(clean_categorical_value)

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

    return work_df


def get_feature_input_columns():
    return TEXT_COLUMNS + CATEGORICAL_COLUMNS + BINARY_COLUMNS + ["salary_range"]

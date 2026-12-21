# Feature extraction for RemoteGuard AI:
# 1. Nine structured features scaled with MaxAbsScaler
# 2. Five EMSCAD categorical metadata columns encoded with OneHotEncoder

import re
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

from src.preprocessing import coerce_binary, safe_str

CATEGORICAL_FEATURE_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

STRUCTURED_FEATURE_NAMES = [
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
    r"\b(?:urgent(?:ly)?\s*(?:hiring|needed|required|apply)?|immediate\s*(?:start|hire|opening|response)|hiring\s*(?:today|immediately|now)|apply\s*(?:now|today|immediately|asap)|limited\s*(?:slots|positions|spots|time)|act\s*(?:fast|now|immediately)|hurry)\b"
    r"|\b(?:no\s+experience\s*(?:needed|required|necessary)|earn\s*(?:up\s+to\s*)?[$£€₹]\s*\d+[\d,]*(?:\s*(?:per|a|/)\s*(?:day|week|hr|hour))|quick\s*(?:cash|money)|guaranteed\s*(?:income|pay|earnings)|make\s+money\s+from\s+home)\b"
    r")",
    re.IGNORECASE,
)


def _check_has_salary(salary_range):
    s = safe_str(salary_range).lower()
    if s == "" or s in ("unspecified", "nan", "none", "n/a", "0-0"):
        return 0
    return 1


def _check_has_requirements(requirements):
    s = safe_str(requirements)
    if len(s) > 0:
        return 1
    return 0


def _combine_contact_search_text(record):
    fields = [
        safe_str(record.get("title", "")),
        safe_str(record.get("company_profile", "")),
        safe_str(record.get("description", "")),
        safe_str(record.get("requirements", "")),
        safe_str(record.get("benefits", "")),
        safe_str(record.get("recruiter_email", "")),
    ]
    non_empty = []
    for f in fields:
        if f != "":
            non_empty.append(f)
    return " ".join(non_empty)


def extract_structured_features_for_record(record):
    # Extract the 9 numeric/binary structured features in exact order
    has_company_logo = coerce_binary(record.get("has_company_logo", 0))
    has_questions = coerce_binary(record.get("has_questions", 0))
    telecommuting = coerce_binary(record.get("telecommuting", 0))
    has_salary = _check_has_salary(record.get("salary_range", ""))
    has_requirements = _check_has_requirements(record.get("requirements", ""))
    desc_length = float(len(safe_str(record.get("description", ""))))

    search_text = _combine_contact_search_text(record)

    if SUSPICIOUS_CONTACT_RE.search(search_text):
        has_suspicious_contact = 1
    else:
        has_suspicious_contact = 0

    if FEE_PATTERN_RE.search(search_text):
        has_fee_pattern = 1
    else:
        has_fee_pattern = 0

    if URGENCY_PATTERN_RE.search(search_text):
        has_urgency_pattern = 1
    else:
        has_urgency_pattern = 0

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


def extract_structured_features_df(df):
    rows = []
    for _, row in df.iterrows():
        rows.append(extract_structured_features_for_record(row))
    if len(rows) == 0:
        return np.empty((0, len(STRUCTURED_FEATURE_NAMES)), dtype=np.float64)
    return np.array(rows, dtype=np.float64)


def extract_structured_features_dict(record):
    values = extract_structured_features_for_record(record)
    result = {}
    for i in range(len(STRUCTURED_FEATURE_NAMES)):
        name = STRUCTURED_FEATURE_NAMES[i]
        result[name] = values[i]
    return result


def extract_categorical_df(df):
    data = {}
    for col in CATEGORICAL_FEATURE_COLUMNS:
        if col in df.columns:
            vals = df[col].apply(lambda v: safe_str(v) if safe_str(v) != "" else "Unspecified")
        else:
            vals = ["Unspecified"] * len(df)
        data[col] = vals
    import pandas as pd
    return pd.DataFrame(data, index=df.index)


def create_categorical_encoder():
    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
        dtype=np.float32,
    )


def create_structured_scaler():
    return MaxAbsScaler()


def fit_feature_transformers(train_df):
    # Fit categorical OneHotEncoder and structured MaxAbsScaler ONLY on training data
    cat_df = extract_categorical_df(train_df)
    cat_encoder = create_categorical_encoder()
    X_cat = cat_encoder.fit_transform(cat_df)

    structured_raw = extract_structured_features_df(train_df)
    scaler = create_structured_scaler()
    X_struct = csr_matrix(scaler.fit_transform(structured_raw), dtype=np.float32)

    X_fused = hstack([X_cat, X_struct], format="csr")
    return cat_encoder, scaler, X_fused


def transform_features(df, cat_encoder, scaler):
    # Transform validation, test, or new data using already-fitted objects
    cat_df = extract_categorical_df(df)
    X_cat = cat_encoder.transform(cat_df)

    structured_raw = extract_structured_features_df(df)
    X_struct = csr_matrix(scaler.transform(structured_raw), dtype=np.float32)

    return hstack([X_cat, X_struct], format="csr")

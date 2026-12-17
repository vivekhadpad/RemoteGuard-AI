"""
Dataset loading and validation module for RemoteGuard AI.

Handles locating the Employment Scam Aegean Dataset (EMSCAD), validating
its schema, inspecting missing values and duplicates, and providing clear
download instructions if the dataset file is missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import pandas as pd

EXPECTED_COLUMNS = [
    "job_id",
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "fraudulent",
]

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"
)


def resolve_dataset_path(base_dir: Optional[Path] = None) -> Path:
    """Locate fake_job_postings.csv in dataset/ or Dataset/ directory."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    candidates = [
        root / "dataset" / "fake_job_postings.csv",
        root / "Dataset" / "fake_job_postings.csv",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return candidates[0]


def get_download_instructions(expected_path: Path) -> str:
    """Return clear instructions for acquiring the EMSCAD dataset."""
    return (
        f"Dataset file not found at: {expected_path}\n\n"
        "Please download the Employment Scam Aegean Dataset (EMSCAD) manually:\n"
        f"1. Visit: {KAGGLE_DATASET_URL}\n"
        "2. Download 'fake_job_postings.csv' (17,880 records, 18 columns).\n"
        f"3. Place the file at: {expected_path}\n"
    )


def validate_dataset_schema(df: pd.DataFrame) -> Tuple[bool, list[str]]:
    """Verify all expected EMSCAD columns are present in the dataframe."""
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    return len(missing_cols) == 0, missing_cols


def load_dataset(
    csv_path: Optional[Path | str] = None,
    base_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load and validate the EMSCAD CSV dataset."""
    path = Path(csv_path) if csv_path else resolve_dataset_path(base_dir)
    if not path.exists():
        raise FileNotFoundError(get_download_instructions(path))

    df = pd.read_csv(path)
    is_valid, missing_cols = validate_dataset_schema(df)
    if not is_valid:
        raise ValueError(
            f"Dataset schema validation failed. Missing expected columns: {missing_cols}"
        )

    if not set(df["fraudulent"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Target column 'fraudulent' must contain only binary values 0 and 1.")

    return df


def summarize_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core dataset diagnostics: shape, missing counts, duplicates, class balance."""
    class_counts = df["fraudulent"].value_counts().to_dict()
    legit_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    total = int(len(df))

    missing_series = df.isnull().sum()
    missing_dict = {
        col: {
            "count": int(cnt),
            "percentage": round(float(cnt) / total * 100, 2) if total > 0 else 0.0,
        }
        for col, cnt in missing_series.items()
    }

    duplicate_rows = int(df.duplicated().sum())
    content_cols = [c for c in df.columns if c not in ("job_id",)]
    duplicate_content = int(df.duplicated(subset=content_cols).sum())

    return {
        "source": "Employment Scam Aegean Dataset (EMSCAD)",
        "source_url": KAGGLE_DATASET_URL,
        "shape": (int(df.shape[0]), int(df.shape[1])),
        "columns": list(df.columns),
        "total_records": total,
        "legitimate_records": legit_count,
        "fraudulent_records": fraud_count,
        "fraud_percentage": round(fraud_count / total * 100, 2) if total > 0 else 0.0,
        "imbalance_ratio": round(legit_count / fraud_count, 2) if fraud_count > 0 else 0.0,
        "duplicate_rows": duplicate_rows,
        "duplicate_content_rows": duplicate_content,
        "missing_values": missing_dict,
    }


if __name__ == "__main__":
    dataframe = load_dataset()
    summary = summarize_dataset(dataframe)
    print(f"Dataset Source : {summary['source']}")
    print(f"Shape          : {summary['shape']}")
    print(f"Legitimate (0) : {summary['legitimate_records']}")
    print(f"Fraudulent (1) : {summary['fraudulent_records']} ({summary['fraud_percentage']}%)")
    print(f"Duplicates     : {summary['duplicate_rows']} exact / {summary['duplicate_content_rows']} content")
    print("Missing Values :")
    for col, info in summary["missing_values"].items():
        if info["count"] > 0:
            print(f"  - {col}: {info['count']} ({info['percentage']}%)")

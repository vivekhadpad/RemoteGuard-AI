# Dataset loading and basic validation for RemoteGuard AI

import os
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


def resolve_dataset_path(base_dir=None):
    # Find where fake_job_postings.csv is saved
    if base_dir is not None:
        root = str(base_dir)
    else:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    path1 = os.path.join(root, "dataset", "fake_job_postings.csv")
    path2 = os.path.join(root, "Dataset", "fake_job_postings.csv")

    if os.path.exists(path1):
        return path1
    if os.path.exists(path2):
        return path2
    return path1


def get_download_instructions(expected_path):
    msg = "Dataset file not found at: " + str(expected_path) + "\n\n"
    msg += "Please download the EMSCAD dataset manually:\n"
    msg += "1. Open: " + KAGGLE_DATASET_URL + "\n"
    msg += "2. Download fake_job_postings.csv (17,880 rows, 18 columns).\n"
    msg += "3. Save it to: " + str(expected_path) + "\n"
    return msg


def validate_dataset_schema(df):
    missing_cols = []
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            missing_cols.append(col)
    is_valid = len(missing_cols) == 0
    return is_valid, missing_cols


def load_dataset(csv_path=None, base_dir=None):
    if csv_path is not None:
        path = str(csv_path)
    else:
        path = resolve_dataset_path(base_dir)

    if not os.path.exists(path):
        raise FileNotFoundError(get_download_instructions(path))

    df = pd.read_csv(path)

    is_valid, missing_cols = validate_dataset_schema(df)
    if not is_valid:
        raise ValueError("Missing expected columns: " + str(missing_cols))

    unique_targets = df["fraudulent"].dropna().unique()
    for val in unique_targets:
        if val not in (0, 1):
            raise ValueError("Target column 'fraudulent' must contain only 0 and 1.")

    return df


def summarize_dataset(df):
    counts = df["fraudulent"].value_counts().to_dict()
    legit_count = int(counts.get(0, 0))
    fraud_count = int(counts.get(1, 0))
    total = int(len(df))

    missing_dict = {}
    missing_series = df.isnull().sum()
    for col in missing_series.index:
        cnt = int(missing_series[col])
        if total > 0:
            pct = round((cnt / total) * 100, 2)
        else:
            pct = 0.0
        missing_dict[col] = {"count": cnt, "percentage": pct}

    duplicate_rows = int(df.duplicated().sum())

    content_cols = []
    for col in df.columns:
        if col != "job_id":
            content_cols.append(col)
    duplicate_content = int(df.duplicated(subset=content_cols).sum())

    if total > 0:
        fraud_pct = round((fraud_count / total) * 100, 2)
    else:
        fraud_pct = 0.0

    if fraud_count > 0:
        ratio = round(legit_count / fraud_count, 2)
    else:
        ratio = 0.0

    summary = {
        "source": "Employment Scam Aegean Dataset (EMSCAD)",
        "source_url": KAGGLE_DATASET_URL,
        "shape": (int(df.shape[0]), int(df.shape[1])),
        "columns": list(df.columns),
        "total_records": total,
        "legitimate_records": legit_count,
        "fraudulent_records": fraud_count,
        "fraud_percentage": fraud_pct,
        "imbalance_ratio": ratio,
        "duplicate_rows": duplicate_rows,
        "duplicate_content_rows": duplicate_content,
        "missing_values": missing_dict,
    }
    return summary


if __name__ == "__main__":
    dataframe = load_dataset()
    info = summarize_dataset(dataframe)
    print("Dataset Source :", info["source"])
    print("Shape          :", info["shape"])
    print("Legitimate (0) :", info["legitimate_records"])
    print("Fraudulent (1) :", info["fraudulent_records"], "(" + str(info["fraud_percentage"]) + "%)")
    print("Duplicates     :", info["duplicate_rows"], "exact /", info["duplicate_content_rows"], "content")
    print("Missing Values :")
    for col, details in info["missing_values"].items():
        if details["count"] > 0:
            print("  -", col, ":", details["count"], "(" + str(details["percentage"]) + "%)")

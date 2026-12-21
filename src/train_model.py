# Main training script for RemoteGuard AI
# Steps:
# 1. Load and clean EMSCAD dataset
# 2. Split 70% train / 15% validation / 15% test without duplicate leakage
# 3. Fit OneHotEncoder (categorical metadata) and MaxAbsScaler (9 structured features) on train only
# 4. Train Majority Baseline, Logistic Regression, Random Forest, and LinearSVC
# 5. Fit sigmoid calibration and pick threshold on validation set
# 6. Evaluate on test set and save models + charts

import hashlib
import json
import os
import time
import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from src.calibration import calibrate_svm_sigmoid, optimize_threshold_on_validation
from src.data_loader import load_dataset, summarize_dataset
from src.evaluation import (
    compute_binary_metrics,
    save_confusion_matrix_plot,
    save_evaluation_reports,
    save_model_comparison_plot,
    save_roc_and_pr_curves,
    save_threshold_plot,
)
from src.feature_engineering import (
    CATEGORICAL_FEATURE_COLUMNS,
    STRUCTURED_FEATURE_NAMES,
    fit_feature_transformers,
    transform_features,
)
from src.preprocessing import preprocess_dataframe


def _content_group_key(row):
    text_parts = [
        str(row.get("title", "")),
        str(row.get("company_profile", "")),
        str(row.get("description", "")),
        str(row.get("requirements", "")),
        str(row.get("benefits", "")),
        str(row.get("salary_range", "")),
        str(row.get("employment_type", "")),
    ]
    payload = "|".join(text_parts)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def split_dataset_leakage_safe(df, random_state=42):
    # Keep identical-content postings in the same split (train, val, or test)
    work = df.copy()
    group_keys = []
    for _, row in work.iterrows():
        group_keys.append(_content_group_key(row))
    work["_group_id"] = group_keys

    group_df = (
        work.groupby("_group_id", as_index=False)["fraudulent"]
        .max()
        .sort_values("_group_id")
        .reset_index(drop=True)
    )

    train_groups, temp_groups = train_test_split(
        group_df,
        test_size=0.30,
        stratify=group_df["fraudulent"],
        random_state=random_state,
    )
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.50,
        stratify=temp_groups["fraudulent"],
        random_state=random_state,
    )

    train_ids = set(train_groups["_group_id"])
    val_ids = set(val_groups["_group_id"])
    test_ids = set(test_groups["_group_id"])

    train_df = work[work["_group_id"].isin(train_ids)].drop(columns=["_group_id"]).reset_index(drop=True)
    val_df = work[work["_group_id"].isin(val_ids)].drop(columns=["_group_id"]).reset_index(drop=True)
    test_df = work[work["_group_id"].isin(test_ids)].drop(columns=["_group_id"]).reset_index(drop=True)
    return train_df, val_df, test_df


def run_training_pipeline(base_dir=None):
    if base_dir is not None:
        root = str(base_dir)
    else:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    models_dir = os.path.join(root, "models")
    reports_dir = os.path.join(root, "reports")
    figures_dir = os.path.join(reports_dir, "figures")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("[1/6] Loading and validating EMSCAD dataset...")
    raw_df = load_dataset(base_dir=root)
    dataset_summary = summarize_dataset(raw_df)

    print("[2/6] Preprocessing fields and metadata...")
    processed_df = preprocess_dataframe(raw_df)
    train_df, val_df, test_df = split_dataset_leakage_safe(processed_df, random_state=42)

    y_train = train_df["fraudulent"].to_numpy(dtype=int)
    y_val = val_df["fraudulent"].to_numpy(dtype=int)
    y_test = test_df["fraudulent"].to_numpy(dtype=int)

    print(
        f"    Splits -> Train: {len(train_df)} ({int(y_train.sum())} fraud), "
        f"Val: {len(val_df)} ({int(y_val.sum())} fraud), "
        f"Test: {len(test_df)} ({int(y_test.sum())} fraud)"
    )

    print("[3/6] Extracting 9 Structured Features and One-Hot Categorical Metadata...")
    t_feat_start = time.perf_counter()
    cat_encoder, scaler, X_train_features = fit_feature_transformers(train_df)
    X_val_features = transform_features(val_df, cat_encoder, scaler)
    X_test_features = transform_features(test_df, cat_encoder, scaler)
    n_cat_features = int(len(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURE_COLUMNS)))
    feat_duration = time.perf_counter() - t_feat_start

    print("[4/6] Training baseline models and primary LinearSVC...")
    t0 = time.perf_counter()
    majority_clf = DummyClassifier(strategy="most_frequent")
    majority_clf.fit(X_train_features, y_train)
    maj_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    logreg_clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)
    logreg_clf.fit(X_train_features, y_train)
    logreg_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=40,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_train_features, y_train)
    rf_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    linear_svm = LinearSVC(class_weight="balanced", C=1.0, max_iter=10000, random_state=42)
    linear_svm.fit(X_train_features, y_train)
    svm_train_time = time.perf_counter() - t0

    print("[5/6] Running sigmoid calibration and validation threshold tuning...")
    t0 = time.perf_counter()
    calibrated_model = calibrate_svm_sigmoid(linear_svm, X_val_features, y_val)
    selected_threshold, threshold_info = optimize_threshold_on_validation(
        calibrated_model, X_val_features, y_val
    )
    cal_duration = time.perf_counter() - t0

    print("[6/6] Evaluating all models on held-out test set...")
    comparison_rows = []
    model_scores_for_curves = {}

    maj_preds = majority_clf.predict(X_test_features)
    maj_probs = majority_clf.predict_proba(X_test_features)[:, 1]
    maj_metrics = compute_binary_metrics(y_test, maj_preds, maj_probs)
    maj_metrics["model_name"] = "Majority Class Baseline"
    maj_metrics["training_time_sec"] = round(maj_train_time, 3)
    comparison_rows.append(maj_metrics)
    model_scores_for_curves["Majority Class Baseline"] = maj_probs

    lr_preds = logreg_clf.predict(X_test_features)
    lr_probs = logreg_clf.predict_proba(X_test_features)[:, 1]
    lr_metrics = compute_binary_metrics(y_test, lr_preds, lr_probs)
    lr_metrics["model_name"] = "Logistic Regression"
    lr_metrics["training_time_sec"] = round(logreg_train_time, 3)
    comparison_rows.append(lr_metrics)
    model_scores_for_curves["Logistic Regression"] = lr_probs

    rf_preds = rf_clf.predict(X_test_features)
    rf_probs = rf_clf.predict_proba(X_test_features)[:, 1]
    rf_metrics = compute_binary_metrics(y_test, rf_preds, rf_probs)
    rf_metrics["model_name"] = "Random Forest"
    rf_metrics["training_time_sec"] = round(rf_train_time, 3)
    comparison_rows.append(rf_metrics)
    model_scores_for_curves["Random Forest"] = rf_probs

    t_pred_start = time.perf_counter()
    svm_test_probs = calibrated_model.predict_proba(X_test_features)[:, 1]
    svm_test_preds = (svm_test_probs >= selected_threshold).astype(int)
    svm_pred_duration = time.perf_counter() - t_pred_start

    svm_metrics = compute_binary_metrics(y_test, svm_test_preds, svm_test_probs)
    svm_metrics["model_name"] = "Proposed Calibrated Linear SVM"
    svm_metrics["training_time_sec"] = round(svm_train_time, 3)
    svm_metrics["prediction_time_sec"] = round(svm_pred_duration, 4)
    svm_metrics["avg_prediction_ms_per_record"] = round(svm_pred_duration / len(test_df) * 1000, 4)
    comparison_rows.append(svm_metrics)
    model_scores_for_curves["Proposed Calibrated Linear SVM"] = svm_test_probs

    svm_default_preds = (svm_test_probs >= 0.50).astype(int)
    svm_default_metrics = compute_binary_metrics(y_test, svm_default_preds, svm_test_probs)

    joblib.dump(cat_encoder, os.path.join(models_dir, "categorical_encoder.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "structured_scaler.pkl"))
    joblib.dump(linear_svm, os.path.join(models_dir, "linear_svm.pkl"))
    joblib.dump(calibrated_model, os.path.join(models_dir, "calibrated_model.pkl"))

    threshold_payload = {
        "classification_threshold": selected_threshold,
        "optimization_objective": threshold_info["optimization_objective"],
        "validation_metrics_at_threshold": threshold_info["validation_metrics_at_threshold"],
        "default_0_5_validation_metrics": threshold_info["default_0_5_metrics"],
        "calibration_method": "sigmoid (Platt scaling on held-out validation split)",
    }
    with open(os.path.join(models_dir, "threshold.json"), "w", encoding="utf-8") as f:
        json.dump(threshold_payload, f, indent=2)

    metadata_payload = {
        "project": "RemoteGuard AI",
        "primary_model": "LinearSVC (class_weight='balanced', C=1.0, max_iter=10000)",
        "calibration": "CalibratedClassifierCV(FrozenEstimator(LinearSVC), method='sigmoid')",
        "classification_threshold": selected_threshold,
        "sklearn_version": sklearn.__version__,
        "random_state": 42,
        "dataset_splits": {
            "total_records": int(len(processed_df)),
            "train_records": int(len(train_df)),
            "train_legitimate": int((y_train == 0).sum()),
            "train_fraudulent": int((y_train == 1).sum()),
            "validation_records": int(len(val_df)),
            "validation_legitimate": int((y_val == 0).sum()),
            "validation_fraudulent": int((y_val == 1).sum()),
            "test_records": int(len(test_df)),
            "test_legitimate": int((y_test == 0).sum()),
            "test_fraudulent": int((y_test == 1).sum()),
        },
        "feature_dimensions": {
            "categorical_onehot_features": n_cat_features,
            "categorical_columns": CATEGORICAL_FEATURE_COLUMNS,
            "structured_features": len(STRUCTURED_FEATURE_NAMES),
            "structured_feature_names": STRUCTURED_FEATURE_NAMES,
            "total_features": int(X_train_features.shape[1]),
        },
        "timings_sec": {
            "feature_extraction": round(feat_duration, 3),
            "linear_svm_training": round(svm_train_time, 3),
            "calibration_and_thresholding": round(cal_duration, 3),
            "test_prediction_total": round(svm_pred_duration, 4),
        },
    }
    with open(os.path.join(models_dir, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    save_confusion_matrix_plot(
        svm_metrics["confusion_matrix"],
        os.path.join(reports_dir, "confusion_matrix.png"),
    )
    save_model_comparison_plot(comparison_rows, os.path.join(figures_dir, "model_comparison.png"))
    save_roc_and_pr_curves(
        y_test,
        model_scores_for_curves,
        os.path.join(figures_dir, "roc_curve.png"),
        os.path.join(figures_dir, "pr_curve.png"),
    )
    save_threshold_plot(threshold_info, os.path.join(figures_dir, "threshold_optimization.png"))

    full_metrics_payload = {
        "dataset_summary": dataset_summary,
        "dataset_splits": metadata_payload["dataset_splits"],
        "feature_dimensions": metadata_payload["feature_dimensions"],
        "threshold_optimization": threshold_payload,
        "threshold_curve": threshold_info["curve"],
        "primary_model_metrics": svm_metrics,
        "primary_model_at_default_0_5": svm_default_metrics,
        "model_comparison": comparison_rows,
        "timings_sec": metadata_payload["timings_sec"],
    }
    save_evaluation_reports(reports_dir, y_test, svm_test_preds, full_metrics_payload)

    print("Training and evaluation complete.")
    return full_metrics_payload


if __name__ == "__main__":
    run_training_pipeline()

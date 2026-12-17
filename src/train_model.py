"""
End-to-end training, calibration, threshold optimization, and evaluation
pipeline for RemoteGuard AI.

Executes strictly without data leakage:
1. Loads EMSCAD and runs identical deterministic preprocessing.
2. Performs leakage-safe stratified 70% / 15% / 15% split (grouping identical
   content postings so duplicates never span train/val/test partitions).
3. Fits Word TF-IDF, Char TF-IDF, and MaxAbsScaler strictly on training data.
4. Trains Majority Baseline, TF-IDF + Logistic Regression, TF-IDF + Random Forest,
   and Proposed Hybrid TF-IDF + Structured Features + LinearSVC (class_weight='balanced',
   C=1.0, max_iter=10000).
5. Fits Sigmoid Calibration and optimizes classification threshold strictly on
   the validation split.
6. Evaluates all models once on the held-out test split and saves models & reports.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import hstack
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
    STRUCTURED_FEATURE_NAMES,
    fit_feature_transformers,
    transform_features,
)
from src.preprocessing import preprocess_dataframe


def _content_group_key(row: pd.Series) -> str:
    payload = "|".join(
        [
            str(row.get("title", "")),
            str(row.get("company_profile", "")),
            str(row.get("description", "")),
            str(row.get("requirements", "")),
            str(row.get("benefits", "")),
            str(row.get("salary_range", "")),
            str(row.get("employment_type", "")),
        ]
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def split_dataset_leakage_safe(
    df: pd.DataFrame,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into 70% train, 15% validation, and 15% test with stratification
    while ensuring identical-content rows stay in the same partition.
    """
    work = df.copy()
    work["_group_id"] = work.apply(_content_group_key, axis=1)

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


def run_training_pipeline(base_dir: Path | None = None) -> Dict[str, Any]:
    """Execute the full training, calibration, evaluation, and artifact persistence pipeline."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and validating EMSCAD dataset...")
    raw_df = load_dataset(base_dir=root)
    dataset_summary = summarize_dataset(raw_df)

    print("[2/6] Preprocessing text and structured fields...")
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

    print("[3/6] Extracting Word TF-IDF, Char TF-IDF, and 9 Structured Features (fit on train only)...")
    t_feat_start = time.perf_counter()
    word_tfidf, char_tfidf, scaler, X_train_hybrid = fit_feature_transformers(train_df)
    X_val_hybrid = transform_features(val_df, word_tfidf, char_tfidf, scaler)
    X_test_hybrid = transform_features(test_df, word_tfidf, char_tfidf, scaler)

    # TF-IDF only matrices for baseline models (LogReg & Random Forest) — slice directly without re-vectorizing
    n_tfidf = len(word_tfidf.vocabulary_) + len(char_tfidf.vocabulary_)
    X_train_tfidf = X_train_hybrid[:, :n_tfidf]
    X_test_tfidf = X_test_hybrid[:, :n_tfidf]
    feat_duration = time.perf_counter() - t_feat_start

    print(
        f"    Feature dims -> Word TF-IDF: {len(word_tfidf.vocabulary_)}, "
        f"Char TF-IDF: {len(char_tfidf.vocabulary_)}, "
        f"Structured: {len(STRUCTURED_FEATURE_NAMES)}, "
        f"Total Hybrid: {X_train_hybrid.shape[1]}"
    )

    print("[4/6] Training baseline models and primary LinearSVC...")
    # 1. Majority Class Baseline
    t0 = time.perf_counter()
    majority_clf = DummyClassifier(strategy="most_frequent")
    majority_clf.fit(X_train_tfidf, y_train)
    maj_train_time = time.perf_counter() - t0

    # 2. TF-IDF + Logistic Regression
    t0 = time.perf_counter()
    logreg_clf = LogisticRegression(
        class_weight="balanced",
        C=1.0,
        max_iter=1000,
        random_state=42,
    )
    logreg_clf.fit(X_train_tfidf, y_train)
    logreg_train_time = time.perf_counter() - t0

    # 3. TF-IDF + Random Forest
    t0 = time.perf_counter()
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=40,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_train_tfidf, y_train)
    rf_train_time = time.perf_counter() - t0

    # 4. Proposed Hybrid TF-IDF + Structured Features + LinearSVC
    t0 = time.perf_counter()
    linear_svm = LinearSVC(
        class_weight="balanced",
        C=1.0,
        max_iter=10000,
        random_state=42,
    )
    linear_svm.fit(X_train_hybrid, y_train)
    svm_train_time = time.perf_counter() - t0

    print("[5/6] Running sigmoid probability calibration and validation threshold optimization...")
    t0 = time.perf_counter()
    calibrated_model = calibrate_svm_sigmoid(linear_svm, X_val_hybrid, y_val)
    selected_threshold, threshold_info = optimize_threshold_on_validation(
        calibrated_model, X_val_hybrid, y_val
    )
    cal_duration = time.perf_counter() - t0
    print(
        f"    Selected Threshold (Val F1-max): {selected_threshold:.4f} | "
        f"Val F1: {threshold_info['validation_metrics_at_threshold']['f1_score']:.4f}"
    )

    print("[6/6] Evaluating all models on held-out test set and generating artifacts...")
    comparison_rows = []
    model_scores_for_curves: Dict[str, np.ndarray] = {}

    # Evaluate Majority Baseline
    maj_preds = majority_clf.predict(X_test_tfidf)
    maj_probs = majority_clf.predict_proba(X_test_tfidf)[:, 1]
    maj_metrics = compute_binary_metrics(y_test, maj_preds, maj_probs)
    maj_metrics["model_name"] = "Majority Class Baseline"
    maj_metrics["training_time_sec"] = round(maj_train_time, 3)
    comparison_rows.append(maj_metrics)
    model_scores_for_curves["Majority Class Baseline"] = maj_probs

    # Evaluate Logistic Regression
    lr_preds = logreg_clf.predict(X_test_tfidf)
    lr_probs = logreg_clf.predict_proba(X_test_tfidf)[:, 1]
    lr_metrics = compute_binary_metrics(y_test, lr_preds, lr_probs)
    lr_metrics["model_name"] = "TF-IDF + Logistic Regression"
    lr_metrics["training_time_sec"] = round(logreg_train_time, 3)
    comparison_rows.append(lr_metrics)
    model_scores_for_curves["TF-IDF + Logistic Regression"] = lr_probs

    # Evaluate Random Forest
    rf_preds = rf_clf.predict(X_test_tfidf)
    rf_probs = rf_clf.predict_proba(X_test_tfidf)[:, 1]
    rf_metrics = compute_binary_metrics(y_test, rf_preds, rf_probs)
    rf_metrics["model_name"] = "TF-IDF + Random Forest"
    rf_metrics["training_time_sec"] = round(rf_train_time, 3)
    comparison_rows.append(rf_metrics)
    model_scores_for_curves["TF-IDF + Random Forest"] = rf_probs

    # Evaluate Proposed Calibrated Linear SVM
    t_pred_start = time.perf_counter()
    svm_test_probs = calibrated_model.predict_proba(X_test_hybrid)[:, 1]
    svm_test_decision = linear_svm.decision_function(X_test_hybrid)
    svm_test_preds = (svm_test_probs >= selected_threshold).astype(int)
    svm_pred_duration = time.perf_counter() - t_pred_start

    svm_metrics = compute_binary_metrics(y_test, svm_test_preds, svm_test_probs)
    svm_metrics["model_name"] = "Proposed Hybrid TF-IDF + Structured + Linear SVM"
    svm_metrics["training_time_sec"] = round(svm_train_time, 3)
    svm_metrics["prediction_time_sec"] = round(svm_pred_duration, 4)
    svm_metrics["avg_prediction_ms_per_record"] = round(svm_pred_duration / len(test_df) * 1000, 4)
    comparison_rows.append(svm_metrics)
    model_scores_for_curves["Proposed Hybrid TF-IDF + Structured + Linear SVM"] = svm_test_probs

    # Also compute Linear SVM default threshold (0.50) metrics for reference transparency
    svm_default_preds = (svm_test_probs >= 0.50).astype(int)
    svm_default_metrics = compute_binary_metrics(y_test, svm_default_preds, svm_test_probs)

    # Persist models
    joblib.dump(word_tfidf, models_dir / "word_tfidf.pkl")
    joblib.dump(char_tfidf, models_dir / "char_tfidf.pkl")
    joblib.dump(scaler, models_dir / "structured_scaler.pkl")
    joblib.dump(linear_svm, models_dir / "linear_svm.pkl")
    joblib.dump(calibrated_model, models_dir / "calibrated_model.pkl")

    threshold_payload = {
        "classification_threshold": selected_threshold,
        "optimization_objective": threshold_info["optimization_objective"],
        "validation_metrics_at_threshold": threshold_info["validation_metrics_at_threshold"],
        "default_0_5_validation_metrics": threshold_info["default_0_5_metrics"],
        "calibration_method": "sigmoid (Platt scaling on held-out validation split)",
    }
    with open(models_dir / "threshold.json", "w", encoding="utf-8") as f:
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
            "word_tfidf_features": int(len(word_tfidf.vocabulary_)),
            "char_tfidf_features": int(len(char_tfidf.vocabulary_)),
            "structured_features": len(STRUCTURED_FEATURE_NAMES),
            "structured_feature_names": STRUCTURED_FEATURE_NAMES,
            "total_hybrid_features": int(X_train_hybrid.shape[1]),
        },
        "timings_sec": {
            "feature_extraction": round(feat_duration, 3),
            "linear_svm_training": round(svm_train_time, 3),
            "calibration_and_thresholding": round(cal_duration, 3),
            "test_prediction_total": round(svm_pred_duration, 4),
        },
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    # Save charts and evaluation reports
    save_confusion_matrix_plot(
        svm_metrics["confusion_matrix"],
        reports_dir / "confusion_matrix.png",
    )
    save_model_comparison_plot(comparison_rows, figures_dir / "model_comparison.png")
    save_roc_and_pr_curves(
        y_test,
        model_scores_for_curves,
        figures_dir / "roc_curve.png",
        figures_dir / "pr_curve.png",
    )
    save_threshold_plot(threshold_info, figures_dir / "threshold_optimization.png")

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
    print(
        f"Primary Model Test Metrics -> Acc: {svm_metrics['accuracy']:.4f}, "
        f"Prec: {svm_metrics['precision']:.4f}, Rec: {svm_metrics['recall']:.4f}, "
        f"F1: {svm_metrics['f1_score']:.4f}, PR-AUC: {svm_metrics['pr_auc']:.4f}, "
        f"ROC-AUC: {svm_metrics['roc_auc']:.4f}"
    )
    return full_metrics_payload


if __name__ == "__main__":
    run_training_pipeline()

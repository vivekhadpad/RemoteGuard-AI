# Sigmoid probability calibration and validation threshold tuning

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None


def calibrate_svm_sigmoid(linear_svm, X_val, y_val):
    # Fit Platt sigmoid scaling using validation data only
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(linear_svm),
            method="sigmoid",
        )
    else:
        calibrator = CalibratedClassifierCV(
            estimator=linear_svm,
            method="sigmoid",
            cv="prefit",
        )
    calibrator.fit(X_val, y_val)
    return calibrator


def optimize_threshold_on_validation(
    calibrated_model,
    X_val,
    y_val,
    min_threshold=0.10,
    max_threshold=0.90,
    num_steps=161,
):
    # Try different cutoff thresholds on validation probabilities to find best fraud F1
    val_probs = calibrated_model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(min_threshold, max_threshold, num_steps)

    curve = []
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}
    default_0_5_metrics = {}

    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        prec = float(precision_score(y_val, preds, pos_label=1, zero_division=0))
        rec = float(recall_score(y_val, preds, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_val, preds, pos_label=1, zero_division=0))
        acc = float(accuracy_score(y_val, preds))

        point = {
            "threshold": round(float(t), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(acc, 4),
        }
        curve.append(point)

        if abs(float(t) - 0.5) < 0.001:
            default_0_5_metrics = point

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = round(float(t), 4)
            best_metrics = point

    summary = {
        "optimization_objective": "Maximize validation fraudulent-class F1-score",
        "selected_threshold": best_threshold,
        "validation_metrics_at_threshold": best_metrics,
        "default_0_5_metrics": default_0_5_metrics,
        "curve": curve,
    }
    return best_threshold, summary

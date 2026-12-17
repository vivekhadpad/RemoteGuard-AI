"""
Probability calibration and validation threshold optimization for RemoteGuard AI.

LinearSVC outputs uncalibrated margin scores via decision_function().
This module applies sigmoid-based Platt scaling strictly on the held-out
validation split using CalibratedClassifierCV(FrozenEstimator(...)) and
optimizes the operating classification threshold on validation data to
maximize fraudulent-class F1-score without touching the test set.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - fallback for older scikit-learn
    FrozenEstimator = None  # type: ignore


def calibrate_svm_sigmoid(linear_svm: Any, X_val: Any, y_val: np.ndarray) -> CalibratedClassifierCV:
    """
    Fit sigmoid probability calibration on top of a pre-trained LinearSVC
    strictly using validation features and labels.
    """
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(linear_svm),
            method="sigmoid",
        )
    else:  # pragma: no cover
        calibrator = CalibratedClassifierCV(
            estimator=linear_svm,
            method="sigmoid",
            cv="prefit",
        )
    calibrator.fit(X_val, y_val)
    return calibrator


def optimize_threshold_on_validation(
    calibrated_model: CalibratedClassifierCV,
    X_val: Any,
    y_val: np.ndarray,
    min_threshold: float = 0.10,
    max_threshold: float = 0.90,
    num_steps: int = 161,
) -> Tuple[float, Dict[str, Any]]:
    """
    Sweep probability thresholds on validation probabilities to select the
    operating point maximizing fraudulent-class (class 1) F1-score.

    Returns:
        best_threshold: float
        sweep_summary: dict containing threshold curve points and best metrics.
    """
    val_probs = calibrated_model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(min_threshold, max_threshold, num_steps)

    curve: List[Dict[str, float]] = []
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}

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

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = round(float(t), 4)
            best_metrics = point

    return best_threshold, {
        "optimization_objective": "Maximize validation fraudulent-class F1-score",
        "selected_threshold": best_threshold,
        "validation_metrics_at_threshold": best_metrics,
        "default_0_5_metrics": next(
            (p for p in curve if abs(p["threshold"] - 0.5) < 1e-3),
            {},
        ),
        "curve": curve,
    }

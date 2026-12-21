# Evaluation metrics calculation and report plots for RemoteGuard AI

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(y_true, y_pred, y_scores=None):
    # Compute classification metrics focusing on the fraudulent class (1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn = int(cm[0, 0])
    fp = int(cm[0, 1])
    fn = int(cm[1, 0])
    tp = int(cm[1, 1])

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    pr_auc = None
    roc_auc = None
    if y_scores is not None and len(np.unique(y_true)) > 1:
        pr_auc = round(float(average_precision_score(y_true, y_scores)), 4)
        roc_auc = round(float(roc_auc_score(y_true, y_scores)), 4)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def save_confusion_matrix_plot(
    cm,
    out_path,
    title="Confusion Matrix - Calibrated Linear SVM (Test Set)",
):
    arr = np.array(cm, dtype=int)
    row_sums = arr.sum(axis=1, keepdims=True)
    pcts = np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=float), where=row_sums != 0) * 100

    labels = []
    for i in range(2):
        row_lbl = []
        for j in range(2):
            row_lbl.append(f"{arr[i, j]:,}\n({pcts[i, j]:.1f}%)")
        labels.append(row_lbl)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sns.heatmap(
        arr,
        annot=np.array(labels),
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Predicted: Legitimate (0)", "Predicted: Fraudulent (1)"],
        yticklabels=["Actual: Legitimate (0)", "Actual: Fraudulent (1)"],
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.savefig(str(out_path), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_model_comparison_plot(comparison_rows, out_path):
    df = pd.DataFrame(comparison_rows)
    metrics = ["precision", "recall", "f1_score", "pr_auc"]
    labels = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    colors = ["#60A5FA", "#34D399", "#F59E0B", "#A78BFA"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    x = np.arange(len(df))
    width = 0.19

    for idx in range(len(metrics)):
        m = metrics[idx]
        lbl = labels[idx]
        col = colors[idx]
        vals = df[m].fillna(0.0).values
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=lbl, color=col)
        for j in range(len(bars)):
            bar = bars[j]
            v = vals[j]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["model_name"], rotation=10, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (Fraudulent Class)")
    ax.set_title("Model Comparison on Held-Out EMSCAD Test Set", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", ncol=4)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.savefig(str(out_path), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_roc_and_pr_curves(y_test, model_scores, roc_path, pr_path):
    palette = {
        "Majority Class Baseline": "#94A3B8",
        "Logistic Regression": "#3B82F6",
        "Random Forest": "#10B981",
        "Proposed Calibrated Linear SVM": "#EF4444",
    }

    # ROC Curve
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for name, scores in model_scores.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc_val = roc_auc_score(y_test, scores)
        lw = 2.4 if "Proposed" in name else 1.7
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=palette.get(name), linewidth=lw)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.0, label="Random Chance")
    ax.set_title("ROC Curves on Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.35)
    fig.savefig(str(roc_path), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    baseline_rate = float(np.mean(y_test))
    for name, scores in model_scores.items():
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap_val = average_precision_score(y_test, scores)
        lw = 2.4 if "Proposed" in name else 1.7
        ax.plot(rec, prec, label=f"{name} (PR-AUC = {ap_val:.4f})", color=palette.get(name), linewidth=lw)
    ax.axhline(
        baseline_rate,
        linestyle="--",
        color="#64748B",
        linewidth=1.0,
        label=f"No-Skill Baseline ({baseline_rate:.4f})",
    )
    ax.set_title("Precision-Recall Curves on Held-Out Test Set (Fraudulent Class)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.35)
    fig.savefig(str(pr_path), dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_threshold_plot(threshold_info, out_path):
    curve_df = pd.DataFrame(threshold_info["curve"])
    best_t = threshold_info["selected_threshold"]

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(curve_df["threshold"], curve_df["precision"], label="Precision", color="#3B82F6", linewidth=2.0)
    ax.plot(curve_df["threshold"], curve_df["recall"], label="Recall", color="#10B981", linewidth=2.0)
    ax.plot(curve_df["threshold"], curve_df["f1_score"], label="F1-Score", color="#EF4444", linewidth=2.4)
    ax.axvline(best_t, color="#F59E0B", linestyle="--", linewidth=1.8, label=f"Selected Threshold = {best_t:.4f}")
    ax.set_title("Validation Threshold Optimization (Calibrated Linear SVM)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Classification Threshold (Calibrated Probability)")
    ax.set_ylabel("Score (Fraudulent Class)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    ax.grid(alpha=0.35)
    fig.savefig(str(out_path), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_evaluation_reports(reports_dir, y_test, primary_preds, metrics_payload):
    r_dir = str(reports_dir)
    os.makedirs(r_dir, exist_ok=True)

    metrics_path = os.path.join(r_dir, "model_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    cls_report = classification_report(
        y_test,
        primary_preds,
        target_names=["Legitimate (0)", "Fraudulent (1)"],
        digits=4,
        zero_division=0,
    )
    report_path = os.path.join(r_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("RemoteGuard AI - Calibrated Linear SVM Classification Report (Test Set)\n")
        f.write("=" * 72 + "\n\n")
        f.write(cls_report)
        f.write("\n")

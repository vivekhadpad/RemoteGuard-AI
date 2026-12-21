"""
Generate clean publication-grade System Architecture and ML Workflow diagrams
for RemoteGuard AI (used in the IEEE Research Paper and PowerPoint Presentation).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.63,
        title,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.8,
        color=sub_color,
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.6, mutation_scale=13),
    )


def generate_system_architecture_diagram(out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.95,
        "RemoteGuard AI - System Architecture",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )

    # Layer 1: Input
    _draw_box(
        ax, 0.03, 0.66, 0.20, 0.18,
        "1. Input & Data Layer",
        "Streamlit Form / Batch CSV\nEMSCAD Schema Validation",
        "#EFF6FF", "#2563EB",
    )
    # Layer 2: Preprocessing
    _draw_box(
        ax, 0.28, 0.66, 0.20, 0.18,
        "2. Preprocessing",
        "HTML Stripping, Cleaning\nMissing Metadata Imputation",
        "#EFF6FF", "#2563EB",
    )
    # Layer 3: Feature Engineering
    _draw_box(
        ax, 0.53, 0.66, 0.21, 0.18,
        "3. Feature Engineering",
        "One-Hot Categorical Metadata\n+ 9 MaxAbs-Scaled Features",
        "#EEF2FF", "#4F46E5",
    )
    # Layer 4: Calibrated SVM
    _draw_box(
        ax, 0.78, 0.66, 0.19, 0.18,
        "4. Linear SVM Engine",
        "LinearSVC + Sigmoid Calib.\nVal-Selected Threshold",
        "#FEF2F2", "#DC2626",
    )

    _draw_arrow(ax, 0.23, 0.75, 0.28, 0.75)
    _draw_arrow(ax, 0.48, 0.75, 0.53, 0.75)
    _draw_arrow(ax, 0.74, 0.75, 0.78, 0.75)

    # Parallel Rule Engine
    _draw_box(
        ax, 0.28, 0.34, 0.46, 0.18,
        "5. Independent Fraud Rule Engine (Parallel Heuristic Audit)",
        "Payment / Fee Requests  |  Urgency & Income Lures  |  Free Webmail & Domains  |  Missing Company Info\n(Displayed separately; never alters SVM statistical prediction)",
        "#FFFBEB", "#D97706",
    )
    _draw_arrow(ax, 0.13, 0.66, 0.28, 0.43)

    # Output & Reporting Layer
    _draw_box(
        ax, 0.22, 0.06, 0.58, 0.17,
        "6. Decision Explanation, Risk Stratification & Reporting Layer",
        "Predicted Class (Likely Legitimate / Potentially Fraudulent)  |  Calibrated Probability & SVM Margin\nRisk Tier (Low / Moderate / High)  |  Feature Drivers  |  CSV & PDF Screening Reports",
        "#ECFDF5", "#059669",
    )
    _draw_arrow(ax, 0.875, 0.66, 0.68, 0.23)
    _draw_arrow(ax, 0.51, 0.34, 0.51, 0.23)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_ml_workflow_diagram(out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.94,
        "Leakage-Free Machine Learning & Calibration Workflow",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )

    _draw_box(
        ax, 0.03, 0.56, 0.18, 0.22,
        "EMSCAD (17,880)",
        "17,014 Legit (95.16%)\n866 Fraud (4.84%)",
        "#F8FAFC", "#475569",
    )
    _draw_box(
        ax, 0.25, 0.56, 0.21, 0.22,
        "Leakage-Safe Split",
        "70% Train / 15% Val / 15% Test\nGroup-Stratified Sampling",
        "#EFF6FF", "#2563EB",
    )
    _draw_box(
        ax, 0.50, 0.56, 0.22, 0.22,
        "Fit Transformers (Train)",
        "OneHotEncoder (5 Cat. Cols)\n+ MaxAbsScaler (9 Features)",
        "#EEF2FF", "#4F46E5",
    )
    _draw_box(
        ax, 0.76, 0.56, 0.21, 0.22,
        "Train LinearSVC",
        "class_weight='balanced'\nC=1.0, max_iter=10000",
        "#FEF2F2", "#DC2626",
    )

    _draw_arrow(ax, 0.21, 0.67, 0.25, 0.67)
    _draw_arrow(ax, 0.46, 0.67, 0.50, 0.67)
    _draw_arrow(ax, 0.72, 0.67, 0.76, 0.67)

    # Bottom row: Val calibration -> Threshold -> Test Eval -> Persist
    _draw_box(
        ax, 0.12, 0.16, 0.24, 0.22,
        "Sigmoid Calibration (Val)",
        "CalibratedClassifierCV\nPlatt Scaling on Validation Set",
        "#FFFBEB", "#D97706",
    )
    _draw_box(
        ax, 0.40, 0.16, 0.24, 0.22,
        "Threshold Tuning (Val)",
        "Sweep [0.10, 0.90]\nMaximize Fraud F1-Score",
        "#FFFBEB", "#D97706",
    )
    _draw_box(
        ax, 0.68, 0.16, 0.26, 0.22,
        "Held-Out Test Evaluation",
        "Single Evaluation vs Baselines\nPR-AUC, F1, Confusion Matrix",
        "#ECFDF5", "#059669",
    )

    _draw_arrow(ax, 0.865, 0.56, 0.24, 0.38)
    _draw_arrow(ax, 0.36, 0.27, 0.40, 0.27)
    _draw_arrow(ax, 0.64, 0.27, 0.68, 0.27)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_diagrams(output_dir: Path | None = None) -> None:
    root = Path(__file__).resolve().parent.parent
    fig_dir = Path(output_dir) if output_dir else root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generate_system_architecture_diagram(fig_dir / "system_architecture.png")
    generate_ml_workflow_diagram(fig_dir / "ml_workflow.png")


if __name__ == "__main__":
    generate_all_diagrams()
    print("Generated system_architecture.png and ml_workflow.png")

"""
Exploratory Data Analysis (EDA) module for RemoteGuard AI.

Generates and saves all 10 EMSCAD diagnostic visualizations in reports/figures/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import load_dataset
from src.feature_engineering import extract_structured_features_df, STRUCTURED_FEATURE_NAMES
from src.preprocessing import preprocess_dataframe

PALETTE = {"Legitimate (0)": "#2563EB", "Fraudulent (1)": "#DC2626"}


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_eda_figures(
    df_raw: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Generate all 10 EDA figures from actual EMSCAD data and return file paths."""
    _set_style()
    root = Path(__file__).resolve().parent.parent
    fig_dir = Path(output_dir) if output_dir else root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw_df = df_raw.copy() if df_raw is not None else load_dataset()
    df = preprocess_dataframe(raw_df)
    df["class_label"] = df["fraudulent"].map({0: "Legitimate (0)", 1: "Fraudulent (1)"})

    generated: Dict[str, str] = {}

    # 1. Genuine vs Fraudulent
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["class_label"].value_counts().reindex(["Legitimate (0)", "Fraudulent (1)"])
    bars = ax.bar(counts.index, counts.values, color=["#2563EB", "#DC2626"], width=0.52)
    total = len(df)
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title("Class Distribution: Genuine vs. Fraudulent Postings (EMSCAD)")
    ax.set_ylabel("Number of Job Postings")
    ax.set_ylim(0, max(counts.values) * 1.18)
    generated["class_distribution"] = str(_save_fig(fig, fig_dir / "01_class_distribution.png"))

    # 2. Missing values (from raw_df before imputation)
    missing_pct = (raw_df.isnull().sum() / len(raw_df) * 100).sort_values(ascending=True)
    missing_pct = missing_pct[missing_pct > 0]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.barh(missing_pct.index, missing_pct.values, color="#3B82F6")
    for bar, val in zip(bars, missing_pct.values):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)
    ax.set_title("Missing Values Across EMSCAD Attributes")
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_xlim(0, max(missing_pct.values) * 1.15)
    generated["missing_values"] = str(_save_fig(fig, fig_dir / "02_missing_values.png"))

    # 3. Employment type distribution (normalized proportion within class + counts)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    emp_ct = pd.crosstab(df["employment_type"], df["class_label"], normalize="columns") * 100
    emp_ct = emp_ct.sort_values("Fraudulent (1)", ascending=True)
    emp_ct.plot(kind="barh", ax=ax, color=["#2563EB", "#DC2626"], width=0.7)
    ax.set_title("Employment Type Distribution by Class (%)")
    ax.set_xlabel("Share Within Class (%)")
    ax.set_ylabel("Employment Type")
    ax.legend(title="Class", loc="lower right")
    generated["employment_type_distribution"] = str(
        _save_fig(fig, fig_dir / "03_employment_type_distribution.png")
    )

    # 4. Education distribution (top 8 categories)
    top_edu = df["required_education"].value_counts().head(8).index
    edu_df = df[df["required_education"].isin(top_edu)]
    edu_ct = pd.crosstab(edu_df["required_education"], edu_df["class_label"], normalize="columns") * 100
    edu_ct = edu_ct.sort_values("Fraudulent (1)", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    edu_ct.plot(kind="barh", ax=ax, color=["#2563EB", "#DC2626"], width=0.72)
    ax.set_title("Required Education Distribution (Top Categories) by Class")
    ax.set_xlabel("Share Within Class (%)")
    ax.set_ylabel("Required Education")
    ax.legend(title="Class", loc="lower right")
    generated["education_distribution"] = str(
        _save_fig(fig, fig_dir / "04_education_distribution.png")
    )

    # 5. Experience distribution
    exp_ct = pd.crosstab(df["required_experience"], df["class_label"], normalize="columns") * 100
    exp_ct = exp_ct.sort_values("Fraudulent (1)", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    exp_ct.plot(kind="barh", ax=ax, color=["#2563EB", "#DC2626"], width=0.7)
    ax.set_title("Required Experience Distribution by Class (%)")
    ax.set_xlabel("Share Within Class (%)")
    ax.set_ylabel("Experience Level")
    ax.legend(title="Class", loc="lower right")
    generated["experience_distribution"] = str(
        _save_fig(fig, fig_dir / "05_experience_distribution.png")
    )

    # 6. Industry distribution (Top 10 industries with highest fraud counts / volume)
    top_ind = df["industry"].value_counts().head(10).index
    ind_df = df[df["industry"].isin(top_ind)]
    ind_ct = pd.crosstab(ind_df["industry"], ind_df["class_label"], normalize="columns") * 100
    ind_ct = ind_ct.sort_values("Fraudulent (1)", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ind_ct.plot(kind="barh", ax=ax, color=["#2563EB", "#DC2626"], width=0.72)
    ax.set_title("Top 10 Industries Distribution by Class (%)")
    ax.set_xlabel("Share Within Class (%)")
    ax.set_ylabel("Industry")
    ax.legend(title="Class", loc="lower right")
    generated["industry_distribution"] = str(
        _save_fig(fig, fig_dir / "06_industry_distribution.png")
    )

    # 7. Description length distribution
    df["desc_length_chars"] = df["description"].str.len().clip(upper=5000)
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    sns.kdeplot(
        data=df,
        x="desc_length_chars",
        hue="class_label",
        common_norm=False,
        fill=True,
        alpha=0.25,
        palette=PALETTE,
        ax=ax,
    )
    ax.set_title("Job Description Character Length Distribution (Capped at 5,000)")
    ax.set_xlabel("Description Length (characters)")
    ax.set_ylabel("Density")
    generated["description_length_distribution"] = str(
        _save_fig(fig, fig_dir / "07_description_length_distribution.png")
    )

    # 8. Salary availability
    df["has_salary_flag"] = df["salary_range"].apply(
        lambda x: "Salary Provided" if x and x.lower() not in {"unspecified", "nan", "none"} else "Salary Missing"
    )
    sal_ct = pd.crosstab(df["class_label"], df["has_salary_flag"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    sal_ct.plot(kind="bar", stacked=True, ax=ax, color=["#94A3B8", "#0EA5E9"], width=0.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", color="white", fontweight="bold", fontsize=9)
    ax.set_title("Salary Range Availability by Class")
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Salary Status", loc="upper right")
    generated["salary_availability"] = str(
        _save_fig(fig, fig_dir / "08_salary_availability.png")
    )

    # 9. Company logo availability
    df["logo_flag"] = df["has_company_logo"].map({1: "Logo Present (1)", 0: "No Logo (0)"})
    logo_ct = pd.crosstab(df["class_label"], df["logo_flag"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    logo_ct.plot(kind="bar", stacked=True, ax=ax, color=["#2563EB", "#F59E0B"], width=0.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", color="white", fontweight="bold", fontsize=9)
    ax.set_title("Company Logo Availability: Legitimate vs. Fraudulent")
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Logo Status", loc="upper right")
    generated["company_logo_availability"] = str(
        _save_fig(fig, fig_dir / "09_company_logo_availability.png")
    )

    # 10. Fraudulent advertisement characteristics (binary structured indicators)
    struct_mat = extract_structured_features_df(df)
    struct_df = pd.DataFrame(struct_mat, columns=STRUCTURED_FEATURE_NAMES)
    struct_df["class_label"] = df["class_label"].values
    binary_cols = [
        "has_company_logo",
        "has_questions",
        "telecommuting",
        "has_salary",
        "has_requirements",
        "has_suspicious_contact",
        "has_fee_pattern",
        "has_urgency_pattern",
    ]
    rates = struct_df.groupby("class_label")[binary_cols].mean().T * 100
    rates = rates[["Legitimate (0)", "Fraudulent (1)"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    rates.plot(kind="barh", ax=ax, color=["#2563EB", "#DC2626"], width=0.72)
    ax.set_title("Structured Risk & Metadata Characteristics: Legitimate vs. Fraudulent (%)")
    ax.set_xlabel("Prevalence Within Class (%)")
    ax.set_ylabel("Structured Feature")
    ax.legend(title="Class")
    generated["fraudulent_characteristics"] = str(
        _save_fig(fig, fig_dir / "10_fraudulent_characteristics.png")
    )

    return generated


if __name__ == "__main__":
    paths = generate_eda_figures()
    print(f"Generated {len(paths)} EDA visualizations:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")

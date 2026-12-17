"""
Inference, explanation, batch CSV screening, and report export module
for RemoteGuard AI.

Loads the persisted TF-IDF vectorizers, MaxAbsScaler, LinearSVC,
CalibratedClassifierCV, and validation-selected classification threshold.
Strictly separates ML model outputs (calibrated probability, SVM decision
score, threshold) from independent rule-based warnings.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import (
    STRUCTURED_FEATURE_NAMES,
    extract_structured_features_dict,
    transform_features,
)
from src.fraud_rules import evaluate_fraud_rules
from src.preprocessing import preprocess_dataframe, preprocess_record, safe_str


@dataclass
class ModelBundle:
    word_tfidf: Any
    char_tfidf: Any
    structured_scaler: Any
    linear_svm: Any
    calibrated_model: Any
    threshold: float
    metadata: Dict[str, Any]


def load_model_bundle(models_dir: Optional[Path | str] = None) -> ModelBundle:
    """
    Load and validate all persisted model artifacts.
    Raises FileNotFoundError or RuntimeError if any required artifact is missing or invalid.
    """
    root = Path(__file__).resolve().parent.parent
    m_dir = Path(models_dir) if models_dir else root / "models"

    required_files = [
        "word_tfidf.pkl",
        "char_tfidf.pkl",
        "structured_scaler.pkl",
        "linear_svm.pkl",
        "calibrated_model.pkl",
        "threshold.json",
        "model_metadata.json",
    ]
    missing = [f for f in required_files if not (m_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Model artifacts are missing: "
            + ", ".join(missing)
            + ". Please run `python -m src.train_model` first."
        )

    try:
        word_tfidf = joblib.load(m_dir / "word_tfidf.pkl")
        char_tfidf = joblib.load(m_dir / "char_tfidf.pkl")
        structured_scaler = joblib.load(m_dir / "structured_scaler.pkl")
        linear_svm = joblib.load(m_dir / "linear_svm.pkl")
        calibrated_model = joblib.load(m_dir / "calibrated_model.pkl")

        with open(m_dir / "threshold.json", "r", encoding="utf-8") as f:
            threshold_data = json.load(f)
        with open(m_dir / "model_metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)

        threshold = float(threshold_data["classification_threshold"])
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"Invalid threshold value: {threshold}")

        # Sanity check model attributes
        for obj, attr in [
            (word_tfidf, "transform"),
            (char_tfidf, "transform"),
            (structured_scaler, "transform"),
            (linear_svm, "decision_function"),
            (calibrated_model, "predict_proba"),
        ]:
            if not hasattr(obj, attr):
                raise RuntimeError(f"Loaded artifact {type(obj).__name__} missing method '{attr}'.")

        return ModelBundle(
            word_tfidf=word_tfidf,
            char_tfidf=char_tfidf,
            structured_scaler=structured_scaler,
            linear_svm=linear_svm,
            calibrated_model=calibrated_model,
            threshold=threshold,
            metadata=metadata,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load RemoteGuard AI model bundle: {exc}") from exc


def determine_risk_level(calibrated_probability: float, threshold: float) -> str:
    """
    Map calibrated fraud probability into Low, Moderate, or High Risk tiers
    anchored around the validation-selected classification threshold.
    """
    if calibrated_probability >= max(threshold + 0.15, 0.70):
        return "High Risk"
    if calibrated_probability >= max(threshold * 0.65, 0.25):
        return "Moderate Risk"
    return "Low Risk"


def _extract_top_feature_drivers(
    X_row: Any,
    bundle: ModelBundle,
    top_k: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Compute linear SVM feature contributions (x_i * w_i) for interpretability.
    Separates risk-increasing (fraud-leaning) vs. risk-decreasing (legitimate-leaning) terms.
    """
    coef = bundle.linear_svm.coef_.ravel()
    word_names = bundle.word_tfidf.get_feature_names_out()
    char_names = bundle.char_tfidf.get_feature_names_out()
    n_word = len(word_names)
    n_char = len(char_names)

    row_coo = X_row.tocoo()
    fraud_drivers: List[Dict[str, Any]] = []
    legit_drivers: List[Dict[str, Any]] = []

    for col_idx, val in zip(row_coo.col, row_coo.data):
        contrib = float(val * coef[col_idx])
        if abs(contrib) < 1e-4:
            continue

        if col_idx < n_word:
            feat_label = f"Word term: '{word_names[col_idx]}'"
            source = "Word TF-IDF"
        elif col_idx < n_word + n_char:
            # Skip noisy char n-grams in user-facing explanation unless prominent
            continue
        else:
            s_idx = col_idx - (n_word + n_char)
            feat_label = f"Structured feature: {STRUCTURED_FEATURE_NAMES[s_idx]}"
            source = "Structured"

        item = {
            "feature": feat_label,
            "source": source,
            "contribution": round(contrib, 4),
        }
        if contrib > 0:
            fraud_drivers.append(item)
        else:
            legit_drivers.append(item)

    fraud_drivers.sort(key=lambda d: d["contribution"], reverse=True)
    legit_drivers.sort(key=lambda d: d["contribution"])

    return {
        "suspicious_drivers": fraud_drivers[:top_k],
        "legitimate_drivers": legit_drivers[:top_k],
    }


def _build_safety_recommendations(
    predicted_label: int,
    risk_level: str,
    rule_warnings: List[Dict[str, str]],
    record: Dict[str, Any],
) -> List[str]:
    """Generate actionable, non-overclaiming candidate safety checks."""
    recs: List[str] = [
        "Verify the company's legal existence, domain age, and official careers page independently before sharing documents.",
        "Never pay registration, training, onboarding, background-check, or equipment deposits to a recruiter.",
    ]
    if any(w["category"] == "Contact" for w in rule_warnings):
        recs.append(
            "Cross-check the recruiter's identity via an official corporate email domain or verified LinkedIn corporate profile."
        )
    if any(w["category"] == "Payment" for w in rule_warnings):
        recs.append(
            "Do not accept check-reimbursement or vendor-equipment purchase instructions; treat upfront financial requests as a critical red flag."
        )
    if not safe_str(record.get("company_website", "")) or not safe_str(record.get("company_profile", "")):
        recs.append(
            "Request official corporate registration details and confirm the job ID directly on the employer's primary website."
        )
    if predicted_label == 1 or risk_level in {"Moderate Risk", "High Risk"}:
        recs.append(
            "Treat this screening output as a preliminary risk alert; conduct manual due diligence before attending interviews or sharing ID numbers."
        )
    else:
        recs.append(
            "A 'Likely Legitimate' screening score indicates alignment with legitimate EMSCAD patterns, not guaranteed employer authenticity."
        )
    return recs


def validate_single_input(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate that a single job advertisement contains minimum meaningful text."""
    title = safe_str(record.get("title", ""))
    desc = safe_str(record.get("description", ""))
    profile = safe_str(record.get("company_profile", ""))
    reqs = safe_str(record.get("requirements", ""))

    if not title and not desc:
        return False, "Please provide at least a Job Title or Job Description before scanning."
    combined_len = len(title) + len(desc) + len(profile) + len(reqs)
    if combined_len < 15:
        return False, "Input text is too short for meaningful NLP screening (minimum 15 characters)."
    return True, ""


def predict_single_job(
    record: Dict[str, Any],
    bundle: Optional[ModelBundle] = None,
) -> Dict[str, Any]:
    """
    Run complete preprocessing, feature extraction, calibrated Linear SVM prediction,
    explanation extraction, and independent rule evaluation for one job advertisement.
    """
    is_valid, err_msg = validate_single_input(record)
    if not is_valid:
        raise ValueError(err_msg)

    active_bundle = bundle if bundle is not None else load_model_bundle()

    t0 = time.perf_counter()
    processed = preprocess_record(record)
    df_single = pd.DataFrame([processed])

    X_hybrid = transform_features(
        df_single,
        active_bundle.word_tfidf,
        active_bundle.char_tfidf,
        active_bundle.structured_scaler,
    )

    decision_score = float(active_bundle.linear_svm.decision_function(X_hybrid)[0])
    calibrated_prob = float(active_bundle.calibrated_model.predict_proba(X_hybrid)[0, 1])
    threshold = float(active_bundle.threshold)
    predicted_label = 1 if calibrated_prob >= threshold else 0
    predicted_category = "Potentially Fraudulent" if predicted_label == 1 else "Likely Legitimate"
    risk_level = determine_risk_level(calibrated_prob, threshold)

    structured_values = extract_structured_features_dict(processed)
    drivers = _extract_top_feature_drivers(X_hybrid, active_bundle)
    rule_warnings = evaluate_fraud_rules(record)
    recommendations = _build_safety_recommendations(
        predicted_label, risk_level, rule_warnings, record
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Positive indicators (metadata completeness & absence of high-severity flags)
    positive_indicators: List[str] = []
    if structured_values["has_company_logo"] == 1:
        positive_indicators.append("Company logo flagged as available.")
    if structured_values["has_requirements"] == 1 and len(processed["requirements"]) >= 25:
        positive_indicators.append("Detailed candidate requirements provided.")
    if structured_values["has_questions"] == 1:
        positive_indicators.append("Structured applicant screening questions included.")
    if len(processed["company_profile"]) >= 80:
        positive_indicators.append("Substantial company profile text provided.")
    if not rule_warnings:
        positive_indicators.append("No heuristic payment, urgency, or contact warnings triggered.")

    return {
        "predicted_label": predicted_label,
        "predicted_category": predicted_category,
        "calibrated_probability": round(calibrated_prob, 4),
        "calibrated_probability_pct": round(calibrated_prob * 100, 2),
        "decision_score": round(decision_score, 4),
        "classification_threshold": round(threshold, 4),
        "risk_level": risk_level,
        "structured_features": structured_values,
        "suspicious_drivers": drivers["suspicious_drivers"],
        "legitimate_drivers": drivers["legitimate_drivers"],
        "positive_indicators": positive_indicators,
        "rule_warnings": rule_warnings,
        "warning_count": len(rule_warnings),
        "recommendations": recommendations,
        "processing_time_ms": elapsed_ms,
        "disclaimer": (
            "Preliminary screening indicator only. RemoteGuard AI estimates statistical "
            "similarity to known fraudulent and legitimate job postings; it does not verify "
            "company registration or guarantee employment safety."
        ),
    }


def predict_batch_dataframe(
    df_input: pd.DataFrame,
    bundle: Optional[ModelBundle] = None,
) -> pd.DataFrame:
    """
    Screen a batch DataFrame of job advertisements.
    Returns a clean DataFrame containing original identifier, title, predicted category,
    calibrated fraud probability, SVM decision score, risk level, and rule warning summaries.
    """
    if df_input is None or df_input.empty:
        raise ValueError("Uploaded CSV contains no records.")

    active_bundle = bundle if bundle is not None else load_model_bundle()
    processed_df = preprocess_dataframe(df_input)
    X_hybrid = transform_features(
        processed_df,
        active_bundle.word_tfidf,
        active_bundle.char_tfidf,
        active_bundle.structured_scaler,
    )

    decision_scores = active_bundle.linear_svm.decision_function(X_hybrid)
    calibrated_probs = active_bundle.calibrated_model.predict_proba(X_hybrid)[:, 1]
    threshold = float(active_bundle.threshold)
    pred_labels = (calibrated_probs >= threshold).astype(int)

    results = []
    for idx, row in df_input.iterrows():
        rec = row.to_dict()
        warnings = evaluate_fraud_rules(rec)
        warning_titles = "; ".join(w["title"] for w in warnings) if warnings else "None"

        pos = len(results)
        prob = float(calibrated_probs[pos])
        score = float(decision_scores[pos])
        label = int(pred_labels[pos])

        identifier = rec.get("job_id", pos + 1)
        results.append(
            {
                "advertisement_id": identifier,
                "title": safe_str(rec.get("title", "")) or "(Untitled)",
                "predicted_category": "Potentially Fraudulent" if label == 1 else "Likely Legitimate",
                "predicted_label": label,
                "calibrated_probability": round(prob, 4),
                "svm_decision_score": round(score, 4),
                "classification_threshold": round(threshold, 4),
                "risk_level": determine_risk_level(prob, threshold),
                "warning_count": len(warnings),
                "warning_indicators": warning_titles,
            }
        )

    return pd.DataFrame(results)


def generate_pdf_report_bytes(
    job_input: Dict[str, Any],
    result: Dict[str, Any],
) -> bytes:
    """Create a downloadable PDF screening report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RGTitle", parent=styles["Heading1"], textColor=colors.HexColor("#101827"), fontSize=16
    )
    h2_style = ParagraphStyle(
        "RGH2", parent=styles["Heading2"], textColor=colors.HexColor("#1E3A8A"), fontSize=12
    )
    body_style = styles["BodyText"]

    story = [
        Paragraph("RemoteGuard AI - Preliminary Job Advertisement Screening Report", title_style),
        Spacer(1, 8),
        Paragraph(
            f"<b>Job Title:</b> {safe_str(job_input.get('title', 'N/A')) or 'N/A'} | "
            f"<b>Company:</b> {safe_str(job_input.get('company_name', 'Unspecified')) or 'Unspecified'}",
            body_style,
        ),
        Spacer(1, 10),
    ]

    summary_data = [
        ["Metric", "Value"],
        ["Predicted Category", result["predicted_category"]],
        ["Risk Category", result["risk_level"]],
        ["Calibrated Fraud Probability", f"{result['calibrated_probability_pct']:.2f}%"],
        ["Raw Linear SVM Decision Score", f"{result['decision_score']:.4f}"],
        ["Classification Threshold", f"{result['classification_threshold']:.4f}"],
        ["Independent Rule Warnings", str(result["warning_count"])],
    ]
    tbl = Table(summary_data, colWidths=[220, 260])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172338")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([tbl, Spacer(1, 12), Paragraph("Independent Rule-Based Warnings", h2_style)])

    if result["rule_warnings"]:
        for w in result["rule_warnings"]:
            story.append(
                Paragraph(
                    f"<b>[{w['severity']}] {w['title']}</b>: {w['explanation']} "
                    f"(Detected: <i>{w['detected_indicator']}</i>)",
                    body_style,
                )
            )
            story.append(Spacer(1, 4))
    else:
        story.append(Paragraph("No heuristic warning rules were triggered.", body_style))

    story.extend([Spacer(1, 10), Paragraph("Recommended Safety Checks", h2_style)])
    for rec in result["recommendations"]:
        story.append(Paragraph(f"- {rec}", body_style))

    story.extend(
        [
            Spacer(1, 12),
            Paragraph(f"<i>Disclaimer: {result['disclaimer']}</i>", body_style),
        ]
    )
    doc.build(story)
    return buffer.getvalue()

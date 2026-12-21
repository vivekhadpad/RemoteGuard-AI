# Prediction, explanation, batch CSV screening, and PDF report export

import io
import json
import os
import time
import joblib
import pandas as pd

from src.feature_engineering import (
    CATEGORICAL_FEATURE_COLUMNS,
    STRUCTURED_FEATURE_NAMES,
    extract_structured_features_dict,
    transform_features,
)
from src.fraud_rules import evaluate_fraud_rules
from src.preprocessing import preprocess_dataframe, preprocess_record, safe_str


class ModelBundle:
    # Simple container to hold all loaded models and threshold
    def __init__(
        self,
        categorical_encoder,
        structured_scaler,
        linear_svm,
        calibrated_model,
        threshold,
        metadata,
    ):
        self.categorical_encoder = categorical_encoder
        self.structured_scaler = structured_scaler
        self.linear_svm = linear_svm
        self.calibrated_model = calibrated_model
        self.threshold = threshold
        self.metadata = metadata


def load_model_bundle(models_dir=None):
    # Load all saved .pkl and .json files from models/
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if models_dir is not None:
        m_dir = str(models_dir)
    else:
        m_dir = os.path.join(root, "models")

    required_files = [
        "categorical_encoder.pkl",
        "structured_scaler.pkl",
        "linear_svm.pkl",
        "calibrated_model.pkl",
        "threshold.json",
        "model_metadata.json",
    ]
    missing = []
    for fname in required_files:
        if not os.path.exists(os.path.join(m_dir, fname)):
            missing.append(fname)

    if len(missing) > 0:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing) + ". Run python -m src.train_model first."
        )

    try:
        categorical_encoder = joblib.load(os.path.join(m_dir, "categorical_encoder.pkl"))
        structured_scaler = joblib.load(os.path.join(m_dir, "structured_scaler.pkl"))
        linear_svm = joblib.load(os.path.join(m_dir, "linear_svm.pkl"))
        calibrated_model = joblib.load(os.path.join(m_dir, "calibrated_model.pkl"))

        with open(os.path.join(m_dir, "threshold.json"), "r", encoding="utf-8") as f:
            threshold_data = json.load(f)
        with open(os.path.join(m_dir, "model_metadata.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)

        threshold = float(threshold_data["classification_threshold"])
        if threshold <= 0.0 or threshold >= 1.0:
            raise ValueError("Invalid threshold value: " + str(threshold))

        return ModelBundle(
            categorical_encoder=categorical_encoder,
            structured_scaler=structured_scaler,
            linear_svm=linear_svm,
            calibrated_model=calibrated_model,
            threshold=threshold,
            metadata=metadata,
        )
    except Exception as exc:
        raise RuntimeError("Failed to load RemoteGuard AI models: " + str(exc)) from exc


def determine_risk_level(calibrated_probability, threshold):
    # Convert calibrated probability into Low, Moderate, or High Risk
    high_cutoff = max(threshold + 0.15, 0.70)
    mod_cutoff = max(threshold * 0.65, 0.25)

    if calibrated_probability >= high_cutoff:
        return "High Risk"
    if calibrated_probability >= mod_cutoff:
        return "Moderate Risk"
    return "Low Risk"


def _extract_top_feature_drivers(X_row, bundle, top_k=6):
    # Find which categorical metadata and structured features pushed the score toward fraud or legitimate
    coef = bundle.linear_svm.coef_.ravel()
    cat_names = bundle.categorical_encoder.get_feature_names_out(CATEGORICAL_FEATURE_COLUMNS)
    n_cat = len(cat_names)

    row_coo = X_row.tocoo()
    fraud_drivers = []
    legit_drivers = []

    for idx in range(len(row_coo.col)):
        col_idx = int(row_coo.col[idx])
        val = float(row_coo.data[idx])
        contrib = float(val * coef[col_idx])

        if abs(contrib) < 0.0001:
            continue

        if col_idx < n_cat:
            feat_label = "Metadata: " + str(cat_names[col_idx])
            source = "Categorical Metadata"
        else:
            s_idx = col_idx - n_cat
            feat_label = "Structured feature: " + STRUCTURED_FEATURE_NAMES[s_idx]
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


def _build_safety_recommendations(predicted_label, risk_level, rule_warnings, record):
    recs = [
        "Verify the company's legal existence, domain age, and official careers page before sharing documents.",
        "Never pay registration, training, onboarding, background-check, or equipment deposits to a recruiter.",
    ]

    has_contact_warn = False
    has_payment_warn = False
    for w in rule_warnings:
        if w["category"] == "Contact":
            has_contact_warn = True
        if w["category"] == "Payment":
            has_payment_warn = True

    if has_contact_warn:
        recs.append("Cross-check the recruiter via an official company email domain or verified LinkedIn page.")
    if has_payment_warn:
        recs.append("Do not accept check-reimbursement or vendor-purchase equipment instructions.")

    if safe_str(record.get("company_website", "")) == "" or safe_str(record.get("company_profile", "")) == "":
        recs.append("Confirm the job ID directly on the employer's main website.")

    if predicted_label == 1 or risk_level in ("Moderate Risk", "High Risk"):
        recs.append("Treat this result as a preliminary warning and do manual checks before sharing ID details.")
    else:
        recs.append("A 'Likely Legitimate' result reflects statistical similarity to genuine EMSCAD posts, not a legal guarantee.")

    return recs


def validate_single_input(record):
    title = safe_str(record.get("title", ""))
    desc = safe_str(record.get("description", ""))
    profile = safe_str(record.get("company_profile", ""))
    reqs = safe_str(record.get("requirements", ""))

    if title == "" and desc == "":
        return False, "Please provide at least a Job Title or Job Description before scanning."
    total_len = len(title) + len(desc) + len(profile) + len(reqs)
    if total_len < 15:
        return False, "Input text is too short for screening (minimum 15 characters)."
    return True, ""


def predict_single_job(record, bundle=None):
    # Clean input, extract features, run calibrated Linear SVM, and run rule checks
    is_valid, err_msg = validate_single_input(record)
    if not is_valid:
        raise ValueError(err_msg)

    if bundle is not None:
        active_bundle = bundle
    else:
        active_bundle = load_model_bundle()

    start_time = time.perf_counter()
    processed = preprocess_record(record)
    df_single = pd.DataFrame([processed])

    X_features = transform_features(
        df_single,
        active_bundle.categorical_encoder,
        active_bundle.structured_scaler,
    )

    decision_score = float(active_bundle.linear_svm.decision_function(X_features)[0])
    calibrated_prob = float(active_bundle.calibrated_model.predict_proba(X_features)[0, 1])
    threshold = float(active_bundle.threshold)

    if calibrated_prob >= threshold:
        predicted_label = 1
        predicted_category = "Potentially Fraudulent"
    else:
        predicted_label = 0
        predicted_category = "Likely Legitimate"

    risk_level = determine_risk_level(calibrated_prob, threshold)
    structured_values = extract_structured_features_dict(processed)
    drivers = _extract_top_feature_drivers(X_features, active_bundle)
    rule_warnings = evaluate_fraud_rules(record)
    recommendations = _build_safety_recommendations(predicted_label, risk_level, rule_warnings, record)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    positive_indicators = []
    if structured_values["has_company_logo"] == 1:
        positive_indicators.append("Company logo flagged as available.")
    if structured_values["has_requirements"] == 1 and len(processed["requirements"]) >= 25:
        positive_indicators.append("Detailed candidate requirements provided.")
    if structured_values["has_questions"] == 1:
        positive_indicators.append("Structured applicant screening questions included.")
    if len(processed["company_profile"]) >= 80:
        positive_indicators.append("Substantial company profile text provided.")
    if len(rule_warnings) == 0:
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


def predict_batch_dataframe(df_input, bundle=None):
    # Screen multiple rows from an uploaded CSV file
    if df_input is None or df_input.empty:
        raise ValueError("Uploaded CSV contains no records.")

    if bundle is not None:
        active_bundle = bundle
    else:
        active_bundle = load_model_bundle()

    processed_df = preprocess_dataframe(df_input)
    X_features = transform_features(
        processed_df,
        active_bundle.categorical_encoder,
        active_bundle.structured_scaler,
    )

    decision_scores = active_bundle.linear_svm.decision_function(X_features)
    calibrated_probs = active_bundle.calibrated_model.predict_proba(X_features)[:, 1]
    threshold = float(active_bundle.threshold)

    results = []
    pos = 0
    for _, row in df_input.iterrows():
        rec = row.to_dict()
        warnings = evaluate_fraud_rules(rec)
        if len(warnings) > 0:
            titles = []
            for w in warnings:
                titles.append(w["title"])
            warning_titles = "; ".join(titles)
        else:
            warning_titles = "None"

        prob = float(calibrated_probs[pos])
        score = float(decision_scores[pos])
        if prob >= threshold:
            label = 1
            cat = "Potentially Fraudulent"
        else:
            label = 0
            cat = "Likely Legitimate"

        identifier = rec.get("job_id", pos + 1)
        ad_title = safe_str(rec.get("title", ""))
        if ad_title == "":
            ad_title = "(Untitled)"

        results.append(
            {
                "advertisement_id": identifier,
                "title": ad_title,
                "predicted_category": cat,
                "predicted_label": label,
                "calibrated_probability": round(prob, 4),
                "svm_decision_score": round(score, 4),
                "classification_threshold": round(threshold, 4),
                "risk_level": determine_risk_level(prob, threshold),
                "warning_count": len(warnings),
                "warning_indicators": warning_titles,
            }
        )
        pos += 1

    return pd.DataFrame(results)


def generate_pdf_report_bytes(job_input, result):
    # Build a downloadable PDF screening report using ReportLab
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

    job_title = safe_str(job_input.get("title", "N/A")) or "N/A"
    company = safe_str(job_input.get("company_name", "Unspecified")) or "Unspecified"

    story = [
        Paragraph("RemoteGuard AI - Preliminary Job Advertisement Screening Report", title_style),
        Spacer(1, 8),
        Paragraph("<b>Job Title:</b> " + job_title + " | <b>Company:</b> " + company, body_style),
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
    story.append(tbl)
    story.append(Spacer(1, 12))
    story.append(Paragraph("Independent Rule-Based Warnings", h2_style))

    if len(result["rule_warnings"]) > 0:
        for w in result["rule_warnings"]:
            line = (
                "<b>[" + w["severity"] + "] " + w["title"] + "</b>: "
                + w["explanation"] + " (Detected: <i>" + w["detected_indicator"] + "</i>)"
            )
            story.append(Paragraph(line, body_style))
            story.append(Spacer(1, 4))
    else:
        story.append(Paragraph("No heuristic warning rules were triggered.", body_style))

    story.append(Spacer(1, 10))
    story.append(Paragraph("Recommended Safety Checks", h2_style))
    for rec in result["recommendations"]:
        story.append(Paragraph("- " + rec, body_style))

    story.append(Spacer(1, 12))
    story.append(Paragraph("<i>Disclaimer: " + result["disclaimer"] + "</i>", body_style))
    doc.build(story)
    return buffer.getvalue()

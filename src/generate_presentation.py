"""
Generate the 14-slide academic PowerPoint presentation
(presentation/RemoteGuard_AI_Presentation.pptx) and accompanying speaker
script (presentation/presentation_script.md) using real experimental metrics,
diagrams, charts, and screenshots of RemoteGuard AI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent.parent

BG_LIGHT = RGBColor(248, 250, 252)      # #F8FAFC
NAVY_DARK = RGBColor(15, 23, 42)        # #0F172A
NAVY_ACCENT = RGBColor(30, 58, 138)     # #1E3A8A
BLUE_ACCENT = RGBColor(37, 99, 235)     # #2563EB
SLATE_TEXT = RGBColor(51, 65, 85)       # #334155
MUTED_TEXT = RGBColor(100, 116, 139)    # #64748B
CARD_BG = RGBColor(255, 255, 255)       # #FFFFFF
CARD_BORDER = RGBColor(203, 213, 225)   # #CBD5E1
SUCCESS_GREEN = RGBColor(22, 163, 74)


def _load_metrics() -> Dict[str, Any]:
    with open(ROOT_DIR / "reports" / "model_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _set_bg(slide: Any, color: RGBColor = BG_LIGHT) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide: Any, title: str, slide_num: int, total: int = 14) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY_ACCENT
    bar.line.fill.background()

    # Title text
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.28), Inches(11.5), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = "Calibri"
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = NAVY_DARK

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(0.95), Inches(12.03), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE_ACCENT
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.05), Inches(12.0), Inches(0.32))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fr = fp.add_run()
    fr.text = f"RemoteGuard AI | M.Tech Data Science | Slide {slide_num} of {total}"
    fr.font.name = "Calibri"
    fr.font.size = Pt(10)
    fr.font.color.rgb = MUTED_TEXT


def _add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: List[str],
    font_size: int = 14,
) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.adjustments[0] = 0.03
    shape.fill.solid()
    shape.fill.fore_color.rgb = CARD_BG
    shape.line.color.rgb = CARD_BORDER
    shape.line.width = Pt(1)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.22),
        Inches(top + 0.16),
        Inches(width - 0.44),
        Inches(height - 0.30),
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = heading
    r0.font.name = "Calibri"
    r0.font.size = Pt(16)
    r0.font.bold = True
    r0.font.color.rgb = NAVY_ACCENT
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(5)
        r = p.add_run()
        r.text = f"•  {b}"
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = SLATE_TEXT


def _add_notes(slide: Any, script_text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = script_text


def _add_image_fit(slide: Any, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.exists():
        return
    from PIL import Image as PILImage
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w_in = iw * ratio
    h_in = ih * ratio
    x_in = left + (max_w - w_in) / 2
    y_in = top + (max_h - h_in) / 2
    slide.shapes.add_picture(str(img_path), Inches(x_in), Inches(y_in), width=Inches(w_in), height=Inches(h_in))


def build_presentation() -> tuple[Path, Path]:
    metrics = _load_metrics()
    ds = metrics["dataset_summary"]
    splits = metrics["dataset_splits"]
    feats = metrics["feature_dimensions"]
    primary = metrics["primary_model_metrics"]
    thresh = metrics["threshold_optimization"]
    comp = metrics["model_comparison"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    scripts: List[tuple[int, str, str]] = []

    # SLIDE 1: Title
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, BG_LIGHT)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(2.1))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY_DARK
    band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(11.7), Inches(1.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "REMOTE GUARD AI"
    r.font.name = "Calibri"
    r.font.size = Pt(38)
    r.font.bold = True
    r.font.color.rgb = RGBColor(255, 255, 255)

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "Machine Learning-Based Detection of Fraudulent Job Advertisements Using Structured Metadata and Linear SVM"
    r2.font.name = "Calibri"
    r2.font.size = Pt(20)
    r2.font.color.rgb = RGBColor(147, 197, 253)

    _add_card(
        s1,
        0.8,
        2.55,
        11.7,
        3.9,
        "M.Tech Data Science — Data Mining and Pattern Recognition",
        [
            "Author: [Student Name]  |  Roll / ID: [Student ID]",
            "Department & University: [Department of Data Science], [University Name]",
            "Core Stack: Python, Scikit-learn (OneHotEncoder, MaxAbsScaler, LinearSVC, Sigmoid Calibration), Streamlit",
            "Source Code: https://github.com/vivekhadpad/RemoteGuard-AI",
        ],
        font_size=16,
    )
    sc1 = (
        "Good morning everyone. Today I am presenting RemoteGuard AI, a machine-learning system I built for "
        "Data Mining and Pattern Recognition. The goal of this work is to detect fraudulent job advertisements using "
        "traditional, interpretable tabular machine learning: nine domain-engineered recruitment indicators, "
        "one-hot encoded categorical metadata, and a sigmoid-calibrated Linear SVM."
    )
    _add_notes(s1, sc1)
    scripts.append((1, "Title", sc1))

    # SLIDE 2: Introduction
    s2 = prs.slides.add_slide(blank_layout)
    _set_bg(s2)
    _add_header(s2, "Introduction", 2)
    _add_card(
        s2,
        0.65,
        1.25,
        5.85,
        5.4,
        "Growth of Online Recruitment Fraud",
        [
            "Remote and work-from-home hiring has expanded globally across job portals.",
            "Scammers publish fake listings impersonating real organizations to steal money or personal data.",
            "Common traps include advance registration fees, paid training courses, and counterfeit equipment-check scams.",
            "Applicants often cannot distinguish subtle deceptive phrasing from genuine startup postings.",
        ],
        font_size=15,
    )
    _add_card(
        s2,
        6.8,
        1.25,
        5.85,
        5.4,
        "Role of Pattern Recognition",
        [
            "Fraudulent postings leave statistical clues in both language and missing corporate metadata.",
            "Tabular feature engineering (One-Hot categorical metadata + 9 domain flags) captures fraud clues cleanly.",
            "Linear Support Vector Machines train rapidly in sparse encoded feature spaces with interpretable weights.",
            "RemoteGuard AI serves as a transparent preliminary screening aid (not an employer verification guarantee).",
        ],
        font_size=15,
    )
    sc2 = (
        "Remote work has made online job portals essential, but it has also created opportunities for employment scams. "
        "Fraudsters ask candidates for advance registration or training fees, use free webmail addresses, and push urgent "
        "deadlines. Pattern recognition can screen these listings early by combining text patterns and missing company metadata. "
        "Importantly, RemoteGuard AI acts as a preliminary screening tool rather than claiming to verify a company legally."
    )
    _add_notes(s2, sc2)
    scripts.append((2, "Introduction", sc2))

    # SLIDE 3: Problem Statement
    s3 = prs.slides.add_slide(blank_layout)
    _set_bg(s3)
    _add_header(s3, "Problem Statement", 3)
    _add_card(
        s3,
        0.65,
        1.25,
        12.0,
        2.3,
        "Core Challenge",
        [
            "Automatically classify job advertisements as Likely Legitimate (0) or Potentially Fraudulent (1) using unstructured text and structured metadata.",
            f"Address severe class imbalance: only {ds['fraudulent_records']} of {ds['total_records']:,} EMSCAD postings ({ds['fraud_percentage']}%) are fraudulent (19.65:1 ratio).",
        ],
        font_size=16,
    )
    _add_card(
        s3,
        0.65,
        3.8,
        5.85,
        2.85,
        "Technical Challenges",
        [
            "Raw accuracy is misleading (95.16% majority baseline has 0% fraud recall).",
            "LinearSVC margins are uncalibrated distances, not probabilities.",
            "Duplicate content postings can leak across splits if not grouped carefully.",
        ],
        font_size=14,
    )
    _add_card(
        s3,
        6.8,
        3.8,
        5.85,
        2.85,
        "Practical User Needs",
        [
            "Explainable risk indicators instead of black-box labels.",
            "Separate heuristic warnings for advance fees, urgency, and suspicious contacts.",
            "Fast single-posting and batch CSV screening in a clean web interface.",
        ],
        font_size=14,
    )
    sc3 = (
        "The core problem is classifying job advertisements under severe class imbalance, where only 4.84 percent of "
        "EMSCAD listings are fraudulent. A naive model predicting everything as legitimate gets 95 percent accuracy while "
        "catching zero scams. Technically, we must also prevent duplicate data leakage, calibrate Linear SVM decision scores "
        "into reliable probabilities, and present clear explanations to job seekers."
    )
    _add_notes(s3, sc3)
    scripts.append((3, "Problem Statement", sc3))

    # SLIDE 4: Objectives
    s4 = prs.slides.add_slide(blank_layout)
    _set_bg(s4)
    _add_header(s4, "Project Objectives", 4)
    _add_card(
        s4,
        0.65,
        1.25,
        12.0,
        5.4,
        "What I Designed and Implemented",
        [
            "1. Validated, cleaned, and explored the authentic EMSCAD dataset (17,880 records) with 10 diagnostic EDA visualizations.",
            "2. Engineered a 203-feature sparse matrix combining 194 one-hot categorical metadata indicators and 9 domain structured features.",
            "3. Trained and compared Majority Baseline, Logistic Regression, Random Forest, and Primary LinearSVC on an identical held-out test set.",
            "4. Applied validation-set sigmoid calibration (Platt scaling) and optimized the classification threshold for fraudulent-class F1.",
            "5. Built an independent 9-category fraud rule engine that warns users without overriding ML predictions.",
            "6. Delivered a complete Streamlit screening web app with single-ad analysis, batch CSV screening, and PDF/CSV reports.",
        ],
        font_size=15,
    )
    sc4 = (
        "In this project, I completed six core objectives: analyzing and cleaning the real EMSCAD dataset, engineering a "
        "structured and categorical metadata feature pipeline, benchmarking Linear SVM against three traditional baselines, "
        "calibrating probabilities and tuning the threshold strictly on validation data, adding an independent rule engine, "
        "and deploying everything in a Streamlit web application."
    )
    _add_notes(s4, sc4)
    scripts.append((4, "Objectives", sc4))

    # SLIDE 5: Existing System & Limitations
    s5 = prs.slides.add_slide(blank_layout)
    _set_bg(s5)
    _add_header(s5, "Existing System and Limitations", 5)
    _add_card(
        s5,
        0.65,
        1.25,
        5.85,
        5.4,
        "Limitations of Existing Approaches",
        [
            "Manual Screening: Slow, inconsistent, and vulnerable to urgent scam pressure.",
            "Keyword-Only Filters: Easily bypassed by typos or paraphrased fee requests.",
            "Accuracy-Driven Models: Under-detect minority fraudulent postings.",
            "Opaque Deep Learning / LLMs: High compute cost, external API dependencies, and limited feature-weight transparency.",
        ],
        font_size=15,
    )
    _add_card(
        s5,
        6.8,
        1.25,
        5.85,
        5.4,
        "Gaps Addressed by RemoteGuard AI",
        [
            "Combines 194 one-hot categorical metadata features with 9 domain signals (logo, salary, fee, urgency, contact).",
            "Distinguishes raw SVM margins from sigmoid-calibrated probabilities.",
            "Reports PR-AUC and fraud F1 rather than relying on accuracy alone.",
        ],
        font_size=15,
    )
    sc5 = (
        "Manual checking is slow, and simple keyword blocklists are easy for scammers to bypass with spelling variations. "
        "On the other hand, deep learning or LLM APIs add heavy cost and lack transparent feature weights. RemoteGuard AI "
        "bridges this gap using lightweight classical tabular ML that combines categorical job metadata, "
        "structured indicators, and calibrated probability scoring."
    )
    _add_notes(s5, sc5)
    scripts.append((5, "Existing System", sc5))

    # SLIDE 6: Proposed System
    s6 = prs.slides.add_slide(blank_layout)
    _set_bg(s6)
    _add_header(s6, "Proposed System: RemoteGuard AI", 6)
    _add_card(
        s6,
        0.65,
        1.25,
        5.85,
        5.4,
        "Traditional ML Core",
        [
            "Deterministic HTML & whitespace cleaning and missing metadata imputation.",
            f"Sparse feature matrix: {feats['categorical_onehot_features']:,} One-Hot Categorical + 9 Scaled Structured = {feats['total_features']:,} features.",
            "Class-weighted LinearSVC (C=1.0, max_iter=10000) for imbalanced margin separation.",
            f"Sigmoid calibration + validation threshold ({thresh['classification_threshold']:.4f}).",
        ],
        font_size=15,
    )
    _add_card(
        s6,
        6.8,
        1.25,
        5.85,
        5.4,
        "Decoupled Safety & UI Layer",
        [
            "Independent 9-category fraud warning engine (payments, urgency, webmail/domains, missing metadata).",
            "Rule warnings never override the statistical SVM prediction.",
            "Risk tiers: Low Risk, Moderate Risk, High Risk.",
            "Single-ad scanner, batch CSV screening, PDF/CSV export, and model metrics dashboard.",
        ],
        font_size=15,
    )
    sc6 = (
        "RemoteGuard AI separates statistical prediction from rule-based auditing. First, the calibrated Linear SVM scores the "
        "structured indicators and categorical metadata and outputs a calibrated fraud probability. In parallel, nine independent heuristic "
        "rules highlight specific red flags such as registration fees or free-webmail contacts without altering the SVM score."
    )
    _add_notes(s6, sc6)
    scripts.append((6, "Proposed System", sc6))

    # SLIDE 7: Dataset Description
    s7 = prs.slides.add_slide(blank_layout)
    _set_bg(s7)
    _add_header(s7, "Dataset Description (EMSCAD)", 7)
    _add_card(
        s7,
        0.65,
        1.25,
        5.65,
        5.4,
        "Employment Scam Aegean Dataset",
        [
            f"Total Records: {ds['total_records']:,} across 18 attributes.",
            f"Legitimate (0): {ds['legitimate_records']:,} (95.16%).",
            f"Fraudulent (1): {ds['fraudulent_records']:,} ({ds['fraud_percentage']}%).",
            f"Imbalance Ratio: {ds['imbalance_ratio']}:1.",
            "Duplicates: 0 exact rows; 281 content duplicates (grouped during splitting).",
            "Key Missing Fields: salary_range (83.96%), department (64.58%), company_profile (18.50%).",
        ],
        font_size=14,
    )
    _add_image_fit(s7, ROOT_DIR / "reports" / "figures" / "01_class_distribution.png", 6.55, 1.35, 6.1, 5.1)
    sc7 = (
        "I used the authentic Employment Scam Aegean Dataset containing 17,880 real job postings and 18 columns. "
        "Only 866 postings are fraudulent, giving a 19.65 to 1 imbalance ratio. I also identified significant missingness "
        "in salary range and company profile, as well as 281 content-duplicate postings which I grouped during splitting "
        "to guarantee zero data leakage."
    )
    _add_notes(s7, sc7)
    scripts.append((7, "Dataset Description", sc7))

    # SLIDE 8: Preprocessing & Feature Engineering
    s8 = prs.slides.add_slide(blank_layout)
    _set_bg(s8)
    _add_header(s8, "Data Preprocessing & Feature Engineering", 8)
    _add_card(
        s8,
        0.65,
        1.25,
        5.85,
        5.4,
        f"{feats['total_features']:,}-Dimensional Tabular Representation",
        [
            "Preprocessing: Drop job_id, strip HTML tags, clean missing categorical attributes as 'Unspecified'.",
            f"One-Hot Categorical Metadata ({feats['categorical_onehot_features']:,} features): employment_type, required_experience, required_education, industry, function.",
            "9 Structured Features (MaxAbsScaler): has_company_logo, has_questions, telecommuting, has_salary, has_requirements, desc_length, has_suspicious_contact, has_fee_pattern, has_urgency_pattern.",
        ],
        font_size=13,
    )
    _add_image_fit(s8, ROOT_DIR / "reports" / "figures" / "10_fraudulent_characteristics.png", 6.75, 1.35, 5.95, 5.1)
    sc8 = (
        f"I implemented identical preprocessing for both training and inference. Missing categorical values are imputed as "
        f"'Unspecified' and fused into {feats['categorical_onehot_features']:,} one-hot encoded metadata columns alongside "
        f"nine MaxAbs-scaled structured features ({feats['total_features']:,} total, with no NLP TF-IDF vectorization). "
        "As the chart shows, fraudulent listings have much lower logo presence and higher fee and urgency indicators."
    )
    _add_notes(s8, sc8)
    scripts.append((8, "Preprocessing and Feature Engineering", sc8))

    # SLIDE 9: ML Methodology
    s9 = prs.slides.add_slide(blank_layout)
    _set_bg(s9)
    _add_header(s9, "Proposed Machine Learning Methodology", 9)
    _add_card(
        s9,
        0.65,
        1.25,
        5.45,
        5.4,
        "Leakage-Free Training & Calibration",
        [
            f"Split: Train {splits['train_records']:,} (70%) / Val {splits['validation_records']:,} (15%) / Test {splits['test_records']:,} (15%).",
            "OneHotEncoder & MaxAbsScaler fitted strictly on training partition.",
            "Primary Model: LinearSVC (class_weight='balanced', C=1.0, max_iter=10000).",
            "Calibration: Sigmoid Platt scaling on validation split.",
            f"Threshold Tuning: Swept [0.10, 0.90] on validation -> {thresh['classification_threshold']:.4f} (Val F1 = {thresh['validation_metrics_at_threshold']['f1_score']:.4f}).",
        ],
        font_size=13,
    )
    _add_image_fit(s9, ROOT_DIR / "reports" / "figures" / "ml_workflow.png", 6.3, 1.35, 6.4, 5.1)
    sc9 = (
        "To eliminate data leakage, I fit the categorical encoder and scaler strictly on the 70 percent training split. "
        "I trained a balanced LinearSVC classifier, then fit sigmoid probability calibration on the 15 percent validation "
        f"split. Sweeping candidate thresholds on validation selected {thresh['classification_threshold']:.4f} to maximize "
        "fraudulent-class F1-score, leaving the 15 percent test set completely untouched until final evaluation."
    )
    _add_notes(s9, sc9)
    scripts.append((9, "Machine Learning Methodology", sc9))

    # SLIDE 10: System Architecture
    s10 = prs.slides.add_slide(blank_layout)
    _set_bg(s10)
    _add_header(s10, "System Architecture", 10)
    _add_image_fit(s10, ROOT_DIR / "reports" / "figures" / "system_architecture.png", 0.65, 1.2, 12.0, 5.65)
    sc10 = (
        "This architecture diagram traces the flow of RemoteGuard AI from input to report. User inputs or batch CSV records enter "
        "through Streamlit, undergo deterministic cleaning, and pass into the structured & categorical feature layer and calibrated "
        "Linear SVM. Simultaneously, the independent nine-rule heuristic engine audits payments, urgency, domains, and "
        "company completeness before generating risk tiers and downloadable CSV or PDF reports."
    )
    _add_notes(s10, sc10)
    scripts.append((10, "System Architecture", sc10))

    # SLIDE 11: Web Application Screenshots
    s11 = prs.slides.add_slide(blank_layout)
    _set_bg(s11)
    _add_header(s11, "Web Application Screenshots (Streamlit)", 11)
    _add_image_fit(s11, ROOT_DIR / "reports" / "screenshots" / "01_home_dashboard.png", 0.55, 1.2, 4.0, 5.45)
    _add_image_fit(s11, ROOT_DIR / "reports" / "screenshots" / "02_job_scanner.png", 4.65, 1.2, 4.0, 5.45)
    _add_image_fit(s11, ROOT_DIR / "reports" / "screenshots" / "03_model_performance.png", 8.75, 1.2, 4.0, 5.45)
    sc11 = (
        "These are live screenshots captured directly from the running RemoteGuard AI Streamlit application: "
        "the Home Dashboard summarizing dataset and model metrics, the Job Scanner supporting single and batch CSV "
        "screening, and the Model Performance dashboard displaying real evaluation charts and error analysis."
    )
    _add_notes(s11, sc11)
    scripts.append((11, "Web Application Screenshots", sc11))

    # SLIDE 12: Experimental Results & Model Comparison
    s12 = prs.slides.add_slide(blank_layout)
    _set_bg(s12)
    _add_header(s12, "Experimental Results & Model Comparison (Test Set: N = 2,706)", 12)

    # Compact comparison table on top
    rows_cnt = len(comp) + 1
    tbl_shape = s12.shapes.add_table(rows_cnt, 7, Inches(0.65), Inches(1.18), Inches(12.03), Inches(2.05))
    tbl = tbl_shape.table
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "PR-AUC", "ROC-AUC"]
    col_widths = [Inches(4.53), Inches(1.25), Inches(1.25), Inches(1.25), Inches(1.25), Inches(1.25), Inches(1.25)]
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = w
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY_ACCENT
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = "Calibri"
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)

    for i, row in enumerate(comp, start=1):
        vals = [
            row["model_name"],
            f"{row['accuracy']:.4f}",
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
            f"{row['f1_score']:.4f}",
            f"{row['pr_auc']:.4f}" if row["pr_auc"] is not None else "N/A",
            f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "N/A",
        ]
        is_prop = "Proposed" in row["model_name"]
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(239, 246, 255) if is_prop else CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = v
            r.font.name = "Calibri"
            r.font.size = Pt(11.5)
            r.font.bold = is_prop
            r.font.color.rgb = NAVY_DARK

    _add_image_fit(s12, ROOT_DIR / "reports" / "confusion_matrix.png", 0.65, 3.4, 5.7, 3.55)
    _add_image_fit(s12, ROOT_DIR / "reports" / "figures" / "model_comparison.png", 6.6, 3.4, 6.08, 3.55)
    sc12 = (
        f"On the untouched 2,706-record test set, the Majority Baseline scores {comp[0]['f1_score']:.4f} F1 despite {comp[0]['accuracy']*100:.2f}% accuracy. "
        f"Logistic Regression reaches {comp[1]['recall']*100:.2f}% recall but triggers {comp[1]['false_positive']} false positives ({comp[1]['f1_score']:.4f} F1). "
        f"Random Forest achieves the highest F1 ({comp[2]['f1_score']:.4f}) and PR-AUC ({comp[2]['pr_auc']:.4f}) by capturing non-linear metadata interactions. "
        f"My calibrated Linear SVM achieves the highest non-trivial accuracy ({primary['accuracy']*100:.2f}%) and precision ({primary['precision']*100:.2f}%) "
        f"with {primary['false_positive']} false positives, {primary['recall']*100:.2f}% recall, {primary['f1_score']:.4f} F1-score, and {primary['pr_auc']:.4f} PR-AUC."
    )
    _add_notes(s12, sc12)
    scripts.append((12, "Experimental Results", sc12))

    # SLIDE 13: Conclusion & Future Scope
    s13 = prs.slides.add_slide(blank_layout)
    _set_bg(s13)
    _add_header(s13, "Conclusion and Future Scope", 13)
    _add_card(
        s13,
        0.65,
        1.25,
        5.85,
        5.4,
        "Conclusion",
        [
            f"Tabular ML with {feats['categorical_onehot_features']:,} one-hot metadata features and 9 structured signals runs without any NLP vectorization.",
            f"Calibrated LinearSVC achieves {primary['accuracy']*100:.2f}% accuracy, {primary['f1_score']:.4f} F1, and {primary['avg_prediction_ms_per_record']:.4f} ms/ad inference; Random Forest reaches {comp[2]['f1_score']:.4f} F1 / {comp[2]['pr_auc']:.4f} PR-AUC.",
            "Decoupled 9-rule warning engine provides human-readable risk transparency.",
            "System preserves responsible screening boundaries without overclaiming corporate authentication.",
        ],
        font_size=14,
    )
    _add_card(
        s13,
        6.8,
        1.25,
        5.85,
        5.4,
        "Limitations & Future Scope",
        [
            "EMSCAD reflects 2012–2014 job postings with masked contact tokens; continuous dataset refresh is beneficial.",
            "Integrate live WHOIS / DNS domain-age checks for recruiter websites.",
            "Support multilingual recruitment fraud datasets across regional job boards.",
            "Add moderator feedback loops to monitor concept drift over time.",
        ],
        font_size=14,
    )
    sc13 = (
        "To wrap up, RemoteGuard AI shows that well-engineered traditional machine learning gives strong "
        "precision, calibrated probabilities, and fast inference for employment fraud screening. Next, "
        "I plan to add live domain-age checks, multilingual corpora, and periodic drift monitoring."
    )
    _add_notes(s13, sc13)
    scripts.append((13, "Conclusion and Future Scope", sc13))

    # SLIDE 14: References
    s14 = prs.slides.add_slide(blank_layout)
    _set_bg(s14)
    _add_header(s14, "References", 14)
    _add_card(
        s14,
        0.65,
        1.25,
        12.0,
        5.4,
        "Academic & Dataset References (IEEE Format)",
        [
            "[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, 'Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset,' Future Internet, vol. 9, no. 1, p. 6, 2017.",
            "[2] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' J. Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
            "[3] J. Platt, 'Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,' Advances in Large Margin Classifiers, MIT Press, pp. 61–74, 1999.",
            "[4] G. Salton and C. Buckley, 'Term-weighting approaches in automatic text retrieval,' Information Processing & Management, vol. 24, no. 5, pp. 513–523, 1988.",
            "[5] C. Cortes and V. Vapnik, 'Support-vector networks,' Machine Learning, vol. 20, no. 3, pp. 273–297, 1995.",
            "[6] T. Saito and M. Rehmsmeier, 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,' PLOS ONE, vol. 10, no. 3, 2015.",
            "[7] Employment Scam Aegean Dataset (EMSCAD), Kaggle: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction",
        ],
        font_size=12.5,
    )
    sc14 = (
        "These are the primary academic references and dataset sources used in developing RemoteGuard AI. "
        "Thank you for your attention. I am happy to answer any questions."
    )
    _add_notes(s14, sc14)
    scripts.append((14, "References", sc14))

    pres_dir = ROOT_DIR / "presentation"
    pres_dir.mkdir(parents=True, exist_ok=True)
    pptx_path = pres_dir / "RemoteGuard_AI_Presentation.pptx"
    prs.save(str(pptx_path))

    script_path = pres_dir / "presentation_script.md"
    lines = [
        "# RemoteGuard AI: Slide-by-Slide Presentation Script\n",
        "Use this script alongside `RemoteGuard_AI_Presentation.pptx` (speaker notes are also embedded inside every slide).\n",
    ]
    for num, title, text in scripts:
        lines.append(f"## Slide {num}: {title}\n\n{text}\n")
    script_path.write_text("\n".join(lines), encoding="utf-8")

    return pptx_path, script_path


if __name__ == "__main__":
    p_pptx, p_script = build_presentation()
    print(f"Generated PPTX  : {p_pptx}")
    print(f"Generated Script: {p_script}")

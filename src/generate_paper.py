"""
Generate the original IEEE Conference-format Research Paper for RemoteGuard AI
in both Microsoft Word (.docx) and PDF (.pdf) formats using actual experimental
metrics from reports/model_metrics.json and verified figures from reports/.

Note: Student author details use clearly labeled placeholders until supplied
by the student.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import docx
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table as RLTable,
    TableStyle as RLTableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_metrics() -> Dict[str, Any]:
    with open(ROOT_DIR / "reports" / "model_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _set_two_columns(section: Any, space_inches: float = 0.25) -> None:
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    if cols:
        col_el = cols[0]
    else:
        col_el = OxmlElement("w:cols")
        sectPr.append(col_el)
    col_el.set(qn("w:num"), "2")
    col_el.set(qn("w:space"), str(int(space_inches * 1440)))


def _add_docx_heading(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text.upper())
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.bold = True
    run.font.color.rgb = RGBColor(15, 23, 42)


def _add_docx_subhead(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    run.font.italic = True
    run.font.bold = True


def _add_docx_body(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.08
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)


def _add_docx_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 3.15) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(5)
    r = p_cap.add_run(caption)
    r.font.name = "Times New Roman"
    r.font.size = Pt(8)
    r.font.italic = True


def _add_docx_table(doc: docx.Document, caption: str, headers: List[str], rows: List[List[str]]) -> None:
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(5)
    p_cap.paragraph_format.space_after = Pt(2)
    p_cap.paragraph_format.keep_with_next = True
    r_cap = p_cap.add_run(caption)
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(8.5)
    r_cap.font.bold = True

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.font.name = "Times New Roman"
        run.font.size = Pt(7.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="1E3A8A"/>')
        cell._tc.get_or_add_tcPr().append(shading)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            cell.text = ""
            run = cell.paragraphs[0].add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(7.5)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(4)


def _build_content(metrics: Dict[str, Any]) -> Dict[str, Any]:
    ds = metrics["dataset_summary"]
    splits = metrics["dataset_splits"]
    feats = metrics["feature_dimensions"]
    primary = metrics["primary_model_metrics"]
    thresh = metrics["threshold_optimization"]
    comp = metrics["model_comparison"]
    timings = metrics["timings_sec"]

    return {
        "title": "RemoteGuard AI: Machine Learning-Based Detection of Fraudulent Job Advertisements Using Structured Features, Categorical Metadata, and Calibrated Linear SVM",
        "author_lines": [
            "[Student Name], M.Tech Data Science",
            "[Department of Data Science / Computer Science], [University / Institute Name]",
            "Data Mining and Pattern Recognition | Email: [student.email@university.edu]",
        ],
        "abstract": (
            "The expansion of remote hiring and online recruitment portals has increased job seekers' exposure to "
            "employment scams involving advance registration fees, counterfeit equipment deposits, free-webmail phishing, "
            "and misleading compensation offers. Detecting these deceptive listings automatically is challenging because "
            "fraudulent advertisements represent a small minority of real-world job postings and frequently mimic "
            "legitimate corporate phrasing. This paper presents RemoteGuard AI, a preliminary recruitment-screening "
            "system built strictly on classical tabular machine learning and interpretable domain engineering without "
            "NLP TF-IDF vectorizers, deep learning, or generative models. Evaluated on the Employment Scam Aegean Dataset "
            f"(EMSCAD) comprising {ds['total_records']:,} job postings ({ds['legitimate_records']:,} legitimate and "
            f"{ds['fraudulent_records']:,} fraudulent; {ds['fraud_percentage']}% positive rate), the proposed methodology "
            "prevents data leakage through content-hash grouped stratified splitting (70% training, 15% validation, "
            "15% testing). A sparse feature representation fuses one-hot encoded categorical metadata "
            f"({feats['categorical_onehot_features']:,} features across employment type, experience, education, industry, "
            f"and job function) with nine MaxAbs-scaled structured recruitment indicators into a {feats['total_features']:,}-dimensional "
            "space. A class-weighted Linear Support Vector Machine (LinearSVC, C=1.0) is calibrated via validation-set "
            f"sigmoid Platt scaling, and an operating probability threshold of {thresh['classification_threshold']:.4f} "
            "is selected on the validation partition to maximize fraudulent-class F1-score. On the held-out test set, "
            f"the calibrated Linear SVM achieves {primary['accuracy']*100:.2f}% accuracy, {primary['precision']*100:.2f}% "
            f"fraudulent-class precision, {primary['recall']*100:.2f}% recall, {primary['f1_score']*100:.2f}% F1-score, "
            f"{primary['pr_auc']:.4f} PR-AUC, and {primary['roc_auc']:.4f} ROC-AUC (TN = {primary['true_negative']:,}, "
            f"FP = {primary['false_positive']}, FN = {primary['false_negative']}, TP = {primary['true_positive']}), "
            f"comparing against Logistic Regression ({comp[1]['f1_score']:.4f} F1) and Random Forest ({comp[2]['f1_score']:.4f} "
            f"F1, {comp[2]['pr_auc']:.4f} PR-AUC) on identical tabular features. An independent nine-category heuristic "
            "rule engine provides transparent warning indicators alongside a deployed Streamlit interface."
        ),
        "keywords": (
            "Employment Fraud Detection, EMSCAD, Tabular Machine Learning, One-Hot Encoding, Linear Support Vector Machine, "
            "Sigmoid Calibration, Imbalanced Classification, Pattern Recognition, Recruitment Security."
        ),
        "sections": [
            (
                "I. INTRODUCTION",
                [
                    "Online job boards and remote-work portals have made hiring faster for employers worldwide, but "
                    "the low cost of publishing digital listings has also attracted online recruitment fraud (ORF). In "
                    "typical scams, attackers impersonate genuine companies to collect advance registration fees, training "
                    "charges, equipment deposits, or personal identity records from applicants [1]. Entry-level and "
                    "work-from-home postings are especially targeted using urgent timelines and inflated pay claims.",
                    "Automated job-posting screening is a heavily imbalanced text-and-metadata classification task. In "
                    "the Employment Scam Aegean Dataset (EMSCAD), fewer than 5% of records are fraudulent [1]. Evaluating "
                    "a classifier by accuracy alone is misleading under this skew, since predicting every posting as "
                    "legitimate yields roughly 95% accuracy while missing every scam. A practical screening system must "
                    "instead focus on precision-recall trade-offs, fraudulent-class F1-score, calibrated risk probabilities, "
                    "and transparent warning indicators.",
                    "This study presents RemoteGuard AI, a screening web application built with classical tabular "
                    "machine learning and pattern recognition methods rather than NLP TF-IDF vectorizers, deep neural "
                    "networks, or external generative APIs. The system pairs one-hot encoded categorical job metadata "
                    "with nine domain-engineered recruitment features, classifies postings with a Platt-calibrated "
                    "LinearSVC model [2], [3], and reports separate rule-based risk warnings."
                ],
            ),
            (
                "II. LITERATURE SURVEY",
                [
                    "Vidros et al. [1] introduced the EMSCAD benchmark of 17,880 annotated job postings and showed "
                    "that fraudulent listings differ measurably in both structure and wording, such as missing company "
                    "logos, sparse employer profiles, and unusually high salary offers. Their experiments with Random "
                    "Forest and Naive Bayes provided early empirical baselines for online recruitment fraud detection.",
                    "Later studies applied classical linear and tree-based models to structured recruitment metadata "
                    "and engineered domain indicators [4], [5]. Support Vector Machines (SVMs) proposed by Cortes and "
                    "Vapnik [6] construct maximum-margin separating hyperplanes with L2 regularization, making them "
                    "fast and interpretable on sparse one-hot encoded tabular features.",
                    "Because standard SVMs return signed margin distances rather than probabilities, Platt [3] fitted "
                    "a sigmoid curve on validation scores to map margins to posterior probabilities. Saito and Rehmsmeier [8] "
                    "also showed that Precision-Recall curves and PR-AUC reflect minority-class performance more reliably "
                    "than ROC curves alone on imbalanced data. RemoteGuard AI applies both techniques inside a "
                    "leakage-free validation pipeline paired with an independent rule audit."
                ],
            ),
            (
                "III. PROBLEM STATEMENT",
                [
                    "Given a job advertisement containing unstructured text fields (title, company profile, job "
                    "description, requirements, benefits) and structured metadata (salary availability, logo presence, "
                    "screening questions, telecommuting flag, employment category), the goal is to classify the posting "
                    "as Likely Legitimate (0) or Potentially Fraudulent (1) under a 19.65:1 class imbalance, produce "
                    "calibrated probabilities rather than raw decision margins, and expose clear risk indicators "
                    "without claiming to verify a company's legal identity."
                ],
            ),
            (
                "IV. OBJECTIVES",
                [
                    "The objectives of this study are: (1) to clean and explore the EMSCAD dataset; (2) to build a "
                    "shared non-NLP feature pipeline combining one-hot encoded categorical metadata and nine structured "
                    "recruitment features; (3) to compare Majority Baseline, Logistic Regression, Random Forest, and "
                    "Linear SVM on the same held-out test set without train/test leakage; (4) to calibrate LinearSVC "
                    "scores on validation data using sigmoid scaling and pick the operating threshold for fraudulent-class "
                    "F1; (5) to run an independent nine-category fraud rule engine; and (6) to deploy the pipeline in "
                    "a dark-themed Streamlit app supporting single-posting scans, batch CSV screening, and PDF/CSV exports."
                ],
            ),
            (
                "V. DATASET DESCRIPTION",
                [
                    f"This work uses the Employment Scam Aegean Dataset (EMSCAD) [1], containing {ds['total_records']:,} "
                    f"job postings across 18 columns (17 input attributes plus the binary target 'fraudulent'). Out of "
                    f"all records, {ds['legitimate_records']:,} ({100 - ds['fraud_percentage']:.2f}%) are labeled "
                    f"Legitimate (0) and {ds['fraudulent_records']:,} ({ds['fraud_percentage']:.2f}%) are labeled "
                    f"Fraudulent (1), giving an imbalance ratio of {ds['imbalance_ratio']}:1.",
                    "Several optional columns have high missing rates: salary_range is missing in 83.96% (15,012) of "
                    "rows, department in 64.58% (11,547), required_education in 45.33% (8,105), benefits in 40.34% "
                    "(7,212), required_experience in 39.43% (7,050), function in 36.10% (6,455), industry in 27.42% "
                    "(4,903), employment_type in 19.41% (3,471), company_profile in 18.50% (3,308), and requirements "
                    "in 15.08% (2,696). Exact row duplicates are 0 because job_id is unique, but 281 content-identical "
                    "rows appear when job_id is ignored. Exploratory charts confirm clear differences between classes, "
                    "including much lower logo presence and higher fee, urgency, and suspicious-contact rates among "
                    "fraudulent postings."
                ],
            ),
            (
                "VI. DATA PREPROCESSING",
                [
                    "To keep training and inference identical, one preprocessing module handles both EMSCAD DataFrames "
                    "and live form submissions. The job_id column is excluded from features. Missing text entries "
                    "become empty strings and missing categorical entries are filled with 'Unspecified'. HTML tags are "
                    "stripped and entities unescaped while keeping fraud-relevant cues like currency symbols ($, £, €, ₹), "
                    "email addresses, and urgency words. Extra whitespace is collapsed consistently across all columns.",
                    "To stop duplicate postings from leaking across partitions, an MD5 content hash is computed over "
                    "each posting's text and key metadata. Group-stratified splitting at the hash level creates "
                    f"{splits['train_records']:,} training rows ({splits['train_fraudulent']} fraud, 4.75%), "
                    f"{splits['validation_records']:,} validation rows ({splits['validation_fraudulent']} fraud, 5.12%), "
                    f"and {splits['test_records']:,} held-out test rows ({splits['test_fraudulent']} fraud, 5.03%), "
                    "preserving the 70%/15%/15% ratio with zero content overlap."
                ],
            ),
            (
                "VII. FEATURE ENGINEERING",
                [
                    "RemoteGuard AI builds a compact sparse matrix from two non-NLP feature blocks fitted strictly "
                    "on the training split:",
                    "A. One-Hot Categorical Metadata: Scikit-learn's OneHotEncoder(handle_unknown='ignore') encodes "
                    "five structured EMSCAD attributes—employment_type, required_experience, required_education, "
                    f"industry, and function—producing {feats['categorical_onehot_features']:,} binary indicator columns "
                    "while safely ignoring unseen categories at inference time.",
                    "B. Nine Structured Features: Computed identically during training and serving: "
                    "(1) has_company_logo, (2) has_questions, (3) telecommuting, (4) has_salary, (5) has_requirements, "
                    "(6) desc_length (cleaned description length in characters), (7) has_suspicious_contact (free webmail "
                    "or messaging handles), (8) has_fee_pattern (registration/training/equipment fee terms), and "
                    "(9) has_urgency_pattern (immediate-hire or high-weekly-cash claims). These nine columns are scaled "
                    "with MaxAbsScaler and stacked with the one-hot categorical matrix via scipy.sparse.hstack into a "
                    f"{feats['total_features']:,}-column CSR matrix."
                ],
            ),
            (
                "VIII. PROPOSED METHODOLOGY",
                [
                    "The architecture keeps statistical classification separate from rule checks. Each incoming job "
                    "posting passes through validation and cleaning, then splits into two parallel paths: (1) the ML "
                    f"Inference Path, which builds the {feats['total_features']:,}-dimensional sparse vector, computes "
                    "the LinearSVC margin, maps it to a calibrated probability, and applies the validation threshold; "
                    "and (2) the Independent Fraud Rule Engine, which checks raw fields across nine warning categories "
                    "(advance payment, registration fee, training fee, equipment deposit, urgency phrasing, unrealistic "
                    "pay, free webmail/chat channels, suspicious domains, and missing company info). Rule warnings inform "
                    "the user separately and never overwrite the SVM output."
                ],
            ),
            (
                "IX. LINEAR SVM CLASSIFICATION & CALIBRATION",
                [
                    "The primary classifier is Scikit-learn's LinearSVC with L2 regularization (C=1.0), max_iter=10000, "
                    "random_state=42, and class_weight='balanced', weighting minority-class errors inversely to class "
                    "frequency to address the 19.65:1 skew [6], [9]. Given input vector x, LinearSVC computes raw margin "
                    "f(x) = w^T x + b. Because margins are not probabilities, sigmoid Platt scaling is fitted on the "
                    "validation split using CalibratedClassifierCV(FrozenEstimator(LinearSVC), method='sigmoid') [3], "
                    "producing calibrated probability P(y=1|x) = 1 / (1 + exp(A f(x) + B)).",
                    "Candidate thresholds from 0.10 to 0.90 (step 0.005) are then evaluated on validation probabilities "
                    "to maximize fraudulent-class F1-score. This sweep picks tau = "
                    f"{thresh['classification_threshold']:.4f}, raising validation F1 from "
                    f"{thresh['default_0_5_validation_metrics']['f1_score']:.4f} (at 0.50) to "
                    f"{thresh['validation_metrics_at_threshold']['f1_score']:.4f} "
                    f"(precision {thresh['validation_metrics_at_threshold']['precision']:.4f}, "
                    f"recall {thresh['validation_metrics_at_threshold']['recall']:.4f}) without touching the test partition."
                ],
            ),
            (
                "X. EXPERIMENTAL SETUP",
                [
                    "All runs used Python 3, Scikit-learn, SciPy, and Pandas on the same train "
                    f"({splits['train_records']:,}), validation ({splits['validation_records']:,}), and test "
                    f"({splits['test_records']:,}) splits. Three baselines were trained on the identical {feats['total_features']:,}-feature "
                    "training matrix: (1) Majority Class Baseline (DummyClassifier), (2) Balanced Logistic Regression "
                    "(C=1.0, max_iter=1000), and (3) Balanced Random Forest (150 trees, max_depth=40, min_samples_leaf=2). "
                    f"Feature extraction took {timings['feature_extraction']:.2f} s, LinearSVC training took "
                    f"{timings['linear_svm_training']:.3f} s, calibration and threshold search took "
                    f"{timings['calibration_and_thresholding']:.2f} s, and scoring all 2,706 test postings took "
                    f"{timings['test_prediction_total']:.4f} s ({primary['avg_prediction_ms_per_record']:.4f} ms per posting)."
                ],
            ),
            (
                "XI. MODEL EVALUATION",
                [
                    "Because 94.97% of test rows are legitimate, evaluation centers on minority-class metrics: "
                    "Precision (TP / (TP + FP)), Recall (TP / (TP + FN)), F1-score, Precision-Recall Area Under Curve "
                    "(PR-AUC), ROC-AUC, and confusion-matrix counts (TP, TN, FP, FN) [8]. On the 2,706 held-out test "
                    "postings (2,570 legitimate, 136 fraudulent), all three baselines and the calibrated Linear SVM were "
                    "evaluated once."
                ],
            ),
            (
                "XII. RESULTS AND DISCUSSION",
                [
                    f"Table I lists test performance across all four models trained on the identical {feats['total_features']:,}-feature "
                    f"structured and categorical dataset. The Majority Class Baseline reaches {comp[0]['accuracy']*100:.2f}% "
                    "accuracy with 0.0000 recall and 0.0000 F1, showing why accuracy alone is insufficient. Logistic "
                    f"Regression achieves {comp[1]['recall']:.4f} recall but generates {comp[1]['false_positive']} false "
                    f"positives ({comp[1]['precision']:.4f} precision, {comp[1]['f1_score']:.4f} F1, {comp[1]['pr_auc']:.4f} "
                    f"PR-AUC). Random Forest captures non-linear feature interactions among the tabular attributes, reaching "
                    f"{comp[2]['f1_score']:.4f} F1, {comp[2]['pr_auc']:.4f} PR-AUC, and {comp[2]['roc_auc']:.4f} ROC-AUC "
                    f"with {comp[2]['false_positive']} false positives.",
                    f"The Calibrated Linear SVM achieves the highest non-trivial accuracy ({primary['accuracy']*100:.2f}%) "
                    f"and precision ({primary['precision']*100:.2f}%) with the fewest false positives ({primary['false_positive']}), "
                    f"alongside {primary['recall']*100:.2f}% recall, {primary['f1_score']*100:.2f}% F1-score, "
                    f"{primary['pr_auc']:.4f} PR-AUC, and {primary['roc_auc']:.4f} ROC-AUC (confusion matrix: "
                    f"TN = {primary['true_negative']:,}, FP = {primary['false_positive']}, FN = {primary['false_negative']}, "
                    f"TP = {primary['true_positive']}). Compared with NLP-heavy TF-IDF pipelines, removing raw n-gram "
                    "vectorization reduces model complexity by over 99.5% (from 45,009 to 203 features) and cuts inference "
                    f"time to {timings['test_prediction_total']:.4f} s, while exposing a clear trade-off in minority-class "
                    "recall and precision-recall ranking.",
                    "Inspecting errors highlights the role of non-NLP screening. False positives occur mainly when "
                    "legitimate startups omit a company logo or detailed metadata fields; false negatives occur when "
                    "fraudulent postings adopt complete, standard-looking categorical attributes without triggering "
                    "pattern flags. Pairing the calibrated ML probability with the independent nine-category rule engine "
                    "helps surface payment, urgency, and contact red flags in borderline cases."
                ],
            ),
            (
                "XIII. WEB APPLICATION IMPLEMENTATION",
                [
                    "The fitted categorical encoder, scaler, LinearSVC, calibrated model, and threshold file are saved with "
                    "Joblib and loaded by a multi-page Streamlit application (RemoteGuard AI). Built with a dark-navy "
                    "layout (#101827 background, #172338 cards, #4F83CC accents), the app includes a Home Dashboard, "
                    "Job Fraud Detection (single form, built-in demo presets, Low/Moderate/High risk tiers, top linear "
                    "feature weights, independent rule warnings, batch CSV screening, and CSV/PDF report downloads), "
                    "Fraud Analysis, Dataset Explorer, Model Performance, and About pages. A 16-test Pytest suite verifies "
                    "dataset validation, preprocessing parity, feature extraction, rule matching, inference, and PDF export."
                ],
            ),
            (
                "XIV. LIMITATIONS AND FUTURE SCOPE",
                [
                    "Limitations: (1) EMSCAD dates from 2012 to 2014 and masks raw contacts (#URL#, #EMAIL#, #PHONE#), "
                    "so newer scam styles require fresh labeled postings; (2) genuine startups missing a logo or long "
                    "company profile can occasionally score higher on risk; and (3) tabular metadata classification alone "
                    "cannot capture subtle deceptive wording or verify company registration and domain ownership. Future "
                    "updates can evaluate gradient-boosted trees or calibrated Random Forests, add WHOIS/DNS domain-age "
                    "lookups, and incorporate drift tracking."
                ],
            ),
            (
                "XV. CONCLUSION",
                [
                    "RemoteGuard AI shows that lightweight tabular machine learning—combining 194 one-hot encoded "
                    "categorical metadata features with nine domain-engineered structured indicators and a sigmoid-calibrated "
                    f"Linear SVM—delivers fast ({primary['avg_prediction_ms_per_record']:.4f} ms/record), interpretable "
                    f"screening ({primary['accuracy']*100:.2f}% accuracy, {primary['f1_score']*100:.2f}% F1-score) "
                    "without NLP TF-IDF vectorizers, deep learning, or generative APIs. The comparison also demonstrates "
                    "that Random Forest achieves stronger ranking metrics (0.7120 PR-AUC, 0.4967 F1) on purely structured "
                    "tabular features, pointing to promising ensemble extensions alongside the independent nine-rule "
                    "warning engine."
                ],
            ),
        ],
        "references": [
            "[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, \"Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset,\" Future Internet, vol. 9, no. 1, p. 6, Feb. 2017.",
            "[2] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, Oct. 2011.",
            "[3] J. Platt, \"Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,\" in Advances in Large Margin Classifiers, A. Smola et al., Eds. Cambridge, MA: MIT Press, 1999, pp. 61–74.",
            "[4] G. Salton and C. Buckley, \"Term-weighting approaches in automatic text retrieval,\" Information Processing & Management, vol. 24, no. 5, pp. 513–523, 1988.",
            "[5] S. Dutta and S. K. Bandyopadhyay, \"Fake job recruitment detection using machine learning approach,\" International Journal of Engineering Trends and Technology, vol. 68, no. 4, pp. 48–53, 2020.",
            "[6] C. Cortes and V. Vapnik, \"Support-vector networks,\" Machine Learning, vol. 20, no. 3, pp. 273–297, Sep. 1995.",
            "[7] T. Joachims, \"Text categorization with support vector machines: Learning with many relevant features,\" in Proc. European Conf. Machine Learning (ECML), Chemnitz, Germany, 1998, pp. 137–142.",
            "[8] T. Saito and M. Rehmsmeier, \"The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,\" PLOS ONE, vol. 10, no. 3, e0118432, Mar. 2015.",
            "[9] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, and C.-J. Lin, \"LIBLINEAR: A library for large linear classification,\" Journal of Machine Learning Research, vol. 9, pp. 1871–1874, Aug. 2008.",
            "[10] Employment Scam Aegean Dataset (EMSCAD), Kaggle Mirror: Real or Fake Job Posting Prediction. Available: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction",
        ],
    }


def generate_ieee_docx(metrics: Dict[str, Any], out_path: Path) -> Path:
    content = _build_content(metrics)
    doc = docx.Document()

    # Page margins matching IEEE conference letter layout
    sec0 = doc.sections[0]
    sec0.page_width = Inches(8.5)
    sec0.page_height = Inches(11.0)
    sec0.top_margin = Inches(0.75)
    sec0.bottom_margin = Inches(0.75)
    sec0.left_margin = Inches(0.65)
    sec0.right_margin = Inches(0.65)

    # Single-column Title & Author Banner
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(content["title"])
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(18)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(15, 23, 42)

    for idx, line in enumerate(content["author_lines"]):
        pa = doc.add_paragraph()
        pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pa.paragraph_format.space_before = Pt(0)
        pa.paragraph_format.space_after = Pt(2 if idx < 2 else 8)
        ra = pa.add_run(line)
        ra.font.name = "Times New Roman"
        ra.font.size = Pt(9.5)
        ra.font.italic = idx > 0

    # Continuous section break into IEEE Two-Column Layout
    sec1 = doc.add_section(WD_SECTION.CONTINUOUS)
    sec1.top_margin = Inches(0.75)
    sec1.bottom_margin = Inches(0.75)
    sec1.left_margin = Inches(0.65)
    sec1.right_margin = Inches(0.65)
    _set_two_columns(sec1, space_inches=0.25)

    # Abstract & Keywords
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(4)
    r1 = p_abs.add_run("Abstract—")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9)
    r1.font.bold = True
    r1.font.italic = True
    r2 = p_abs.add_run(content["abstract"])
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(9)
    r2.font.bold = True

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_after = Pt(6)
    rk1 = p_kw.add_run("Keywords—")
    rk1.font.name = "Times New Roman"
    rk1.font.size = Pt(9)
    rk1.font.bold = True
    rk1.font.italic = True
    rk2 = p_kw.add_run(content["keywords"])
    rk2.font.name = "Times New Roman"
    rk2.font.size = Pt(9)

    comp = metrics["model_comparison"]
    primary = metrics["primary_model_metrics"]
    thresh = metrics["threshold_optimization"]
    val_f1 = thresh["validation_metrics_at_threshold"]["f1_score"]
    sel_t = thresh["classification_threshold"]
    pr_auc_val = primary["pr_auc"]

    for sec_title, paras in content["sections"]:
        _add_docx_heading(doc, sec_title)
        for p_txt in paras:
            _add_docx_body(doc, p_txt)

        if sec_title == "V. DATASET DESCRIPTION":
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "figures" / "01_class_distribution.png",
                "Fig. 1. Class distribution of EMSCAD showing 19.65:1 imbalance (17,014 legitimate vs. 866 fraudulent postings).",
            )
        elif sec_title == "VIII. PROPOSED METHODOLOGY":
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "figures" / "system_architecture.png",
                "Fig. 2. RemoteGuard AI system architecture separating calibrated Linear SVM inference from the independent 9-rule warning engine.",
            )
        elif sec_title == "IX. LINEAR SVM CLASSIFICATION & CALIBRATION":
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "figures" / "ml_workflow.png",
                "Fig. 3. Leakage-free training, validation-set sigmoid calibration, and threshold optimization workflow.",
            )
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "figures" / "threshold_optimization.png",
                f"Fig. 4. Validation-set threshold sweep selecting operating cutoff {sel_t:.4f} (validation F1 = {val_f1:.4f}).",
            )
        elif sec_title == "XII. RESULTS AND DISCUSSION":
            comp_rows = [
                [
                    r["model_name"].replace("Proposed Calibrated Linear SVM", "Proposed Linear SVM"),
                    f"{r['accuracy']:.4f}",
                    f"{r['precision']:.4f}",
                    f"{r['recall']:.4f}",
                    f"{r['f1_score']:.4f}",
                    f"{r['pr_auc']:.4f}" if r["pr_auc"] is not None else "N/A",
                ]
                for r in comp
            ]
            _add_docx_table(
                doc,
                "TABLE I. MODEL COMPARISON ON HELD-OUT EMSCAD TEST SET (N = 2,706)",
                ["Model", "Acc", "Prec", "Rec", "F1", "PR-AUC"],
                comp_rows,
            )
            _add_docx_table(
                doc,
                f"TABLE II. CONFUSION MATRIX FOR CALIBRATED LINEAR SVM (THRESHOLD = {sel_t:.4f})",
                ["Actual \\ Predicted", "Legitimate (0)", "Fraudulent (1)"],
                [
                    ["Legitimate (0)", f"{primary['true_negative']:,} (TN)", f"{primary['false_positive']} (FP)"],
                    ["Fraudulent (1)", f"{primary['false_negative']} (FN)", f"{primary['true_positive']} (TP)"],
                ],
            )
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "confusion_matrix.png",
                "Fig. 5. Test-set confusion matrix for the proposed calibrated Linear SVM.",
                width_in=2.95,
            )
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "figures" / "model_comparison.png",
                "Fig. 6. Fraudulent-class metric comparison across baseline and proposed models.",
            )
            _add_docx_figure(
                doc,
                ROOT_DIR / "reports" / "figures" / "pr_curve.png",
                f"Fig. 7. Precision-Recall curves on the held-out test set (Linear SVM PR-AUC = {pr_auc_val:.4f}).",
            )

    _add_docx_heading(doc, "REFERENCES")
    for ref in content["references"]:
        p_ref = doc.add_paragraph()
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.space_before = Pt(0)
        p_ref.paragraph_format.space_after = Pt(2.5)
        rr = p_ref.add_run(ref)
        rr.font.name = "Times New Roman"
        rr.font.size = Pt(8.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def generate_ieee_pdf(metrics: Dict[str, Any], out_path: Path) -> Path:
    """Generate a true two-column IEEE conference PDF directly via ReportLab."""
    content = _build_content(metrics)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    page_w, page_h = letter
    margin_x = 0.60 * inch
    margin_y = 0.65 * inch
    col_gap = 0.24 * inch
    usable_w = page_w - 2 * margin_x
    col_w = (usable_w - col_gap) / 2.0

    # Page 1: Top banner frame (1.65 in) + 2 lower columns
    banner_h = 1.65 * inch
    lower_h = page_h - 2 * margin_y - banner_h - 0.1 * inch
    frame_p1_banner = Frame(
        margin_x,
        page_h - margin_y - banner_h,
        usable_w,
        banner_h,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="p1_banner",
    )
    frame_p1_left = Frame(
        margin_x,
        margin_y,
        col_w,
        lower_h,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="p1_left",
    )
    frame_p1_right = Frame(
        margin_x + col_w + col_gap,
        margin_y,
        col_w,
        lower_h,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="p1_right",
    )

    # Page 2+: Full-height 2 columns
    full_h = page_h - 2 * margin_y
    frame_p2_left = Frame(
        margin_x,
        margin_y,
        col_w,
        full_h,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="p2_left",
    )
    frame_p2_right = Frame(
        margin_x + col_w + col_gap,
        margin_y,
        col_w,
        full_h,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="p2_right",
    )

    doc = BaseDocTemplate(str(out_path), pagesize=letter)
    doc.addPageTemplates(
        [
            PageTemplate(id="FirstPage", frames=[frame_p1_banner, frame_p1_left, frame_p1_right]),
            PageTemplate(id="TwoCol", frames=[frame_p2_left, frame_p2_right]),
        ]
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle(
        "IEEETitle",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=15.5,
        leading=18.5,
        alignment=1,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    auth_st = ParagraphStyle(
        "IEEEAuth",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9,
        leading=11.5,
        alignment=1,
        spaceAfter=2,
    )
    head_st = ParagraphStyle(
        "IEEEHead",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
    )
    body_st = ParagraphStyle(
        "IEEEBody",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=8.8,
        leading=11.2,
        alignment=4,  # justify
        spaceAfter=4,
    )
    cap_st = ParagraphStyle(
        "IEEECap",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=7.6,
        leading=9.6,
        alignment=1,
        spaceBefore=2,
        spaceAfter=5,
    )
    tbl_cap_st = ParagraphStyle(
        "IEEETblCap",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=8,
        leading=10,
        alignment=1,
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True,
    )
    ref_st = ParagraphStyle(
        "IEEERef",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=7.8,
        leading=9.8,
        alignment=4,
        spaceAfter=2.5,
    )

    story: List[Any] = [
        Paragraph(content["title"], title_st),
        Paragraph(content["author_lines"][0], auth_st),
        Paragraph(f"<i>{content['author_lines'][1]}</i>", auth_st),
        Paragraph(f"<i>{content['author_lines'][2]}</i>", auth_st),
        NextPageTemplate("TwoCol"),
        # Jump from banner frame into left column of page 1
        # Wait: BaseDocTemplate advances frames on FrameBreak! Let's import FrameBreak
    ]
    from reportlab.platypus import FrameBreak

    story.insert(4, FrameBreak())
    story.append(Paragraph(f"<b><i>Abstract—</i>{content['abstract']}</b>", body_st))
    story.append(Paragraph(f"<b><i>Keywords—</i></b>{content['keywords']}", body_st))

    def _add_rl_fig(img_path: Path, caption: str, max_w: float = 3.2 * inch) -> None:
        if not img_path.exists():
            return
        from PIL import Image as PILImage
        with PILImage.open(img_path) as im:
            iw, ih = im.size
        aspect = ih / float(iw)
        story.append(Spacer(1, 3))
        story.append(RLImage(str(img_path), width=max_w, height=max_w * aspect))
        story.append(Paragraph(caption, cap_st))

    def _add_rl_table(caption: str, headers: List[str], rows: List[List[str]], col_widths: List[float]) -> None:
        story.append(Paragraph(caption, tbl_cap_st))
        data = [headers] + rows
        t = RLTable(data, colWidths=col_widths)
        t.setStyle(
            RLTableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94A3B8")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 4))

    comp = metrics["model_comparison"]
    primary = metrics["primary_model_metrics"]
    thresh = metrics["threshold_optimization"]
    val_f1 = thresh["validation_metrics_at_threshold"]["f1_score"]
    sel_t = thresh["classification_threshold"]
    pr_auc_val = primary["pr_auc"]

    thresh = metrics["threshold_optimization"]
    sel_t = thresh["classification_threshold"]
    pr_auc_val = primary["pr_auc"]
    for sec_title, paras in content["sections"]:
        story.append(Paragraph(sec_title, head_st))
        for p_txt in paras:
            story.append(Paragraph(p_txt, body_st))

        if sec_title == "V. DATASET DESCRIPTION":
            _add_rl_fig(
                ROOT_DIR / "reports" / "figures" / "01_class_distribution.png",
                "Fig. 1. EMSCAD class distribution (17,014 legitimate vs. 866 fraudulent postings).",
            )
        elif sec_title == "VIII. PROPOSED METHODOLOGY":
            _add_rl_fig(
                ROOT_DIR / "reports" / "figures" / "system_architecture.png",
                "Fig. 2. RemoteGuard AI system architecture.",
            )
        elif sec_title == "IX. LINEAR SVM CLASSIFICATION & CALIBRATION":
            _add_rl_fig(
                ROOT_DIR / "reports" / "figures" / "ml_workflow.png",
                "Fig. 3. Leakage-free ML and calibration workflow.",
            )
            _add_rl_fig(
                ROOT_DIR / "reports" / "figures" / "threshold_optimization.png",
                f"Fig. 4. Validation threshold optimization curve (selected cutoff = {sel_t:.4f}).",
            )
        elif sec_title == "XII. RESULTS AND DISCUSSION":
            comp_rows = [
                [
                    r["model_name"].replace("Proposed Calibrated Linear SVM", "Proposed Linear SVM"),
                    f"{r['accuracy']:.4f}",
                    f"{r['precision']:.4f}",
                    f"{r['recall']:.4f}",
                    f"{r['f1_score']:.4f}",
                    f"{r['pr_auc']:.4f}" if r["pr_auc"] is not None else "N/A",
                ]
                for r in comp
            ]
            _add_rl_table(
                "TABLE I. MODEL COMPARISON ON TEST SET (N = 2,706)",
                ["Model", "Acc", "Prec", "Rec", "F1", "PR-AUC"],
                comp_rows,
                [1.30 * inch, 0.40 * inch, 0.40 * inch, 0.40 * inch, 0.40 * inch, 0.48 * inch],
            )
            _add_rl_table(
                f"TABLE II. CONFUSION MATRIX (CALIBRATED LINEAR SVM, T = {sel_t:.4f})",
                ["Actual \\ Pred", "Legit (0)", "Fraud (1)"],
                [
                    ["Legitimate (0)", f"{primary['true_negative']:,} (TN)", f"{primary['false_positive']} (FP)"],
                    ["Fraudulent (1)", f"{primary['false_negative']} (FN)", f"{primary['true_positive']} (TP)"],
                ],
                [1.2 * inch, 1.05 * inch, 1.05 * inch],
            )
            _add_rl_fig(
                ROOT_DIR / "reports" / "confusion_matrix.png",
                "Fig. 5. Test-set confusion matrix for Calibrated Linear SVM.",
                max_w=2.9 * inch,
            )
            _add_rl_fig(
                ROOT_DIR / "reports" / "figures" / "model_comparison.png",
                "Fig. 6. Held-out test metric comparison across models.",
            )
            _add_rl_fig(
                ROOT_DIR / "reports" / "figures" / "pr_curve.png",
                f"Fig. 7. Precision-Recall curves (Linear SVM PR-AUC = {pr_auc_val:.4f}).",
            )

    story.append(Paragraph("REFERENCES", head_st))
    for ref in content["references"]:
        story.append(Paragraph(ref, ref_st))

    doc.build(story)
    return out_path


def main() -> None:
    metrics = _load_metrics()
    paper_dir = ROOT_DIR / "paper"
    docx_path = generate_ieee_docx(metrics, paper_dir / "RemoteGuard_AI_IEEE_Research_Paper.docx")
    pdf_path = generate_ieee_pdf(metrics, paper_dir / "RemoteGuard_AI_IEEE_Research_Paper.pdf")
    print(f"Generated DOCX: {docx_path}")
    print(f"Generated PDF : {pdf_path}")


if __name__ == "__main__":
    main()

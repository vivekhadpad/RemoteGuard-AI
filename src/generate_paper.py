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
        "title": "RemoteGuard AI: Machine Learning-Based Detection of Fraudulent Job Advertisements Using Hybrid TF-IDF, Structured Features, and Calibrated Linear SVM",
        "author_lines": [
            "[Student Name] (Individual M.Tech Data Science Mini-Project)",
            "[Department of Data Science / Computer Science], [University / Institute Name]",
            "Subject: Data Mining and Pattern Recognition | Email: [student.email@university.edu]",
        ],
        "abstract": (
            "The expansion of remote hiring and online recruitment portals has increased job seekers' exposure to "
            "employment scams involving advance registration fees, counterfeit equipment deposits, free-webmail phishing, "
            "and misleading compensation offers. Detecting these deceptive listings automatically is challenging because "
            "fraudulent advertisements represent a small minority of real-world job postings and frequently mimic "
            "legitimate corporate phrasing. This paper presents RemoteGuard AI, a preliminary recruitment-screening "
            "system built strictly on traditional machine learning and interpretable domain engineering without deep "
            "learning or generative models. Evaluated on the Employment Scam Aegean Dataset (EMSCAD) comprising "
            f"{ds['total_records']:,} job postings ({ds['legitimate_records']:,} legitimate and {ds['fraudulent_records']:,} "
            f"fraudulent; {ds['fraud_percentage']}% positive rate), our methodology prevents data leakage through "
            "content-hash grouped stratified splitting (70% training, 15% validation, 15% testing). A sparse hybrid "
            f"representation fuses word-level TF-IDF unigrams and bigrams ({feats['word_tfidf_features']:,} features), "
            f"character-level TF-IDF n-grams ({feats['char_tfidf_features']:,} features), and nine MaxAbs-scaled "
            "structured recruitment indicators into a 45,009-dimensional space. A class-weighted Linear Support Vector "
            "Machine (LinearSVC, C=1.0) is calibrated via validation-set sigmoid Platt scaling, and an operating "
            f"probability threshold of {thresh['classification_threshold']:.4f} is selected on the validation partition "
            "to maximize fraudulent-class F1-score. On the held-out test set, the proposed model achieves "
            f"{primary['accuracy']*100:.2f}% accuracy, {primary['precision']*100:.2f}% fraudulent-class precision, "
            f"{primary['recall']*100:.2f}% recall, {primary['f1_score']*100:.2f}% F1-score, {primary['pr_auc']:.4f} "
            f"PR-AUC, and {primary['roc_auc']:.4f} ROC-AUC, outperforming Logistic Regression (0.8286 F1) and Random "
            "Forest (0.7644 F1) baselines while producing only three false positives. An independent nine-category "
            "heuristic rule engine provides transparent warning indicators alongside a deployed Streamlit interface."
        ),
        "keywords": (
            "Employment Fraud Detection, EMSCAD, TF-IDF, Linear Support Vector Machine, Sigmoid Calibration, "
            "Imbalanced Classification, Pattern Recognition, Recruitment Security."
        ),
        "sections": [
            (
                "I. INTRODUCTION",
                [
                    "Online job boards and remote-work platforms have transformed modern hiring by enabling organizations "
                    "to source talent globally. However, the low barrier to publishing digital job advertisements has also "
                    "facilitated online recruitment fraud (ORF), in which malicious actors impersonate legitimate employers "
                    "to extract advance registration fees, training charges, equipment deposits, or sensitive identity "
                    "documents from applicants [1]. Work-from-home and entry-level roles are particularly susceptible to "
                    "urgent high-pay lures and unofficial communication channels.",
                    "Automated screening of job advertisements is essentially a heavily imbalanced text-and-metadata "
                    "classification problem. In the benchmark Employment Scam Aegean Dataset (EMSCAD), fewer than 5% of "
                    "listings are fraudulent [1]. Consequently, evaluating models purely on overall accuracy is misleading, "
                    "because a trivial classifier predicting every posting as legitimate achieves nearly 95% accuracy while "
                    "detecting zero scams. Effective recruitment-security tools must therefore prioritize precision-recall "
                    "trade-offs, fraudulent-class F1-score, calibrated probability estimates, and transparent risk "
                    "explanations.",
                    "To address these requirements, this individual M.Tech mini-project introduces RemoteGuard AI, an "
                    "end-to-end machine-learning web platform built exclusively with classical NLP and pattern recognition "
                    "techniques. Rather than deploying opaque deep-learning architectures or external generative APIs, the "
                    "system integrates dual-granularity TF-IDF representations, nine domain-engineered recruitment features, "
                    "a class-weighted LinearSVC classifier calibrated via Platt scaling [2], [3], and a decoupled "
                    "rule-based warning engine."
                ],
            ),
            (
                "II. LITERATURE SURVEY",
                [
                    "Vidros et al. [1] introduced the EMSCAD benchmark containing 17,880 annotated job postings and "
                    "demonstrated that fraudulent listings exhibit measurable structural and linguistic differences, such "
                    "as missing company logos, sparse corporate profiles, and suspicious salary promises. Using classical "
                    "classifiers including Random Forest and Naive Bayes, they established empirical baselines for online "
                    "recruitment fraud detection.",
                    "Subsequent studies explored TF-IDF feature representations combined with linear and ensemble models "
                    "to handle high-dimensional sparse text [4], [5]. Support Vector Machines (SVMs) introduced by Cortes "
                    "and Vapnik [6] are well suited for sparse text classification because maximum-margin hyperplanes generalize "
                    "effectively when feature dimensionality exceeds sample count. Joachims [7] showed that linear SVMs "
                    "scale efficiently to tens of thousands of lexical features while resisting overfitting.",
                    "Because standard SVMs output uncalibrated signed margins rather than well-calibrated posterior "
                    "probabilities, Platt [3] proposed fitting a parametric sigmoid function on held-out validation outputs "
                    "to map margins into probability estimates. Furthermore, Saito and Rehmsmeier [8] demonstrated that "
                    "Precision-Recall curves and PR-AUC provide far more informative evaluation than ROC curves alone "
                    "under severe class imbalance. RemoteGuard AI synthesizes these findings into a leakage-free "
                    "calibration and threshold-tuning framework coupled with an independent heuristic audit layer."
                ],
            ),
            (
                "III. PROBLEM STATEMENT",
                [
                    "Given a job advertisement consisting of unstructured descriptive text (title, company profile, job "
                    "description, requirements, benefits) and structured metadata attributes (salary availability, logo "
                    "presence, screening questions, telecommuting status, employment category), the objective is to "
                    "classify the posting as either Likely Legitimate (0) or Potentially Fraudulent (1) under severe class "
                    "imbalance (19.65:1 legitimate-to-fraud ratio), output calibrated risk probabilities rather than raw "
                    "decision margins, and present human-understandable warning indicators without falsely claiming to "
                    "authenticate corporate identity."
                ],
            ),
            (
                "IV. OBJECTIVES",
                [
                    "The primary objectives of this project are: (1) to conduct rigorous preprocessing and exploratory data "
                    "analysis on the authentic EMSCAD dataset; (2) to design a reusable feature pipeline fusing word-level "
                    "TF-IDF, character-level TF-IDF, and nine domain-specific structured features; (3) to train and compare "
                    "traditional ML models—Majority Baseline, Logistic Regression, Random Forest, and Linear SVM—under "
                    "strict zero-leakage train/validation/test splits; (4) to calibrate LinearSVC margins via validation-set "
                    "sigmoid scaling and optimize the classification threshold for fraudulent-class F1; (5) to implement an "
                    "independent nine-category fraud rule engine; and (6) to deliver a dark-themed Streamlit screening "
                    "application supporting single-posting inspection, batch CSV scoring, and PDF/CSV reporting."
                ],
            ),
            (
                "V. DATASET DESCRIPTION",
                [
                    f"This study uses the authentic Employment Scam Aegean Dataset (EMSCAD) [1], comprising {ds['total_records']:,} "
                    f"job advertisements across 18 attributes (17 input columns plus the binary target 'fraudulent'). Of the "
                    f"total records, {ds['legitimate_records']:,} ({100 - ds['fraud_percentage']:.2f}%) are labeled "
                    f"Legitimate (0) and {ds['fraudulent_records']:,} ({ds['fraud_percentage']:.2f}%) are labeled "
                    f"Fraudulent (1), yielding an imbalance ratio of {ds['imbalance_ratio']}:1.",
                    "Missing-value profiling reveals substantial sparsity in optional fields: salary_range is missing in "
                    "83.96% (15,012) of records, department in 64.58% (11,547), required_education in 45.33% (8,105), "
                    "benefits in 40.34% (7,212), required_experience in 39.43% (7,050), function in 36.10% (6,455), "
                    "industry in 27.42% (4,903), employment_type in 19.41% (3,471), company_profile in 18.50% (3,308), "
                    "and requirements in 15.08% (2,696). While exact row duplicates equal 0 (owing to unique job_id keys), "
                    "281 content-identical rows exist when ignoring job_id. Exploratory analysis also confirms strong "
                    "structural differences: fraudulent listings exhibit markedly lower company-logo availability and "
                    "higher rates of fee, urgency, and suspicious contact phrasing."
                ],
            ),
            (
                "VI. DATA PREPROCESSING",
                [
                    "To guarantee training-serving consistency, a single deterministic preprocessing module processes both "
                    "offline EMSCAD DataFrames and live user inputs. The identifier column job_id is excluded from model "
                    "features. Missing text fields are converted to empty strings, while missing categorical fields are "
                    "mapped to 'Unspecified'. Embedded HTML markup is stripped and HTML entities are unescaped while "
                    "preserving fraud-relevant symbols such as currency signs ($, £, €, ₹), email addresses, and urgency "
                    "markers. Whitespace is collapsed and normalized, and the five core text attributes (title, "
                    "company_profile, description, requirements, benefits) are lowercased and concatenated into a unified "
                    "combined_text field.",
                    "To prevent duplicate-driven data leakage across splits, an MD5 content hash is computed over each "
                    "posting's text and key metadata. Stratified group splitting is then performed at the content-group "
                    f"level, producing {splits['train_records']:,} training records ({splits['train_fraudulent']} fraud, "
                    f"4.75%), {splits['validation_records']:,} validation records ({splits['validation_fraudulent']} fraud, "
                    f"5.12%), and {splits['test_records']:,} held-out test records ({splits['test_fraudulent']} fraud, "
                    "5.03%), closely preserving the 70%/15%/15% partition ratio with zero content overlap."
                ],
            ),
            (
                "VII. FEATURE ENGINEERING",
                [
                    "RemoteGuard AI constructs a hybrid sparse feature matrix combining three complementary signal groups "
                    "fitted exclusively on the training partition:",
                    "A. Word-Level TF-IDF: Configured with unigrams and bigrams (ngram_range=(1, 2)), English stop-word "
                    "filtering, min_df=3, max_df=0.95, sublinear term-frequency scaling (1 + log(tf)), and max_features=25,000, "
                    f"yielding {feats['word_tfidf_features']:,} lexical features capturing recruitment phrases and domain terms [4].",
                    "B. Character-Level TF-IDF: Configured with analyzer='char', ngram_range=(3, 4), min_df=5, max_df=0.95, "
                    f"sublinear_tf=True, and max_features=20,000, producing {feats['char_tfidf_features']:,} subword features "
                    "that detect spelling obfuscations, unusual formatting, and currency/contact tokens.",
                    "C. Nine Structured Domain Features: Extracted identically during training and inference: "
                    "(1) has_company_logo, (2) has_questions, (3) telecommuting, (4) has_salary, (5) has_requirements, "
                    "(6) desc_length (character count of cleaned description), (7) has_suspicious_contact (free-webmail or "
                    "chat-app patterns), (8) has_fee_pattern (registration/training/equipment fee expressions), and "
                    "(9) has_urgency_pattern (immediate-hire or high-cash-per-week expressions). These nine features are "
                    "scaled via MaxAbsScaler to preserve sparsity and fused with both TF-IDF matrices via scipy.sparse.hstack, "
                    f"creating a {feats['total_hybrid_features']:,}-dimensional CSR matrix."
                ],
            ),
            (
                "VIII. PROPOSED METHODOLOGY",
                [
                    "The RemoteGuard AI architecture separates statistical classification from heuristic auditing. Incoming "
                    "postings first pass through deterministic validation and text cleaning, then branch into two parallel "
                    "tracks: (1) the Machine Learning Inference Track, which computes the 45,009-dimensional hybrid vector, "
                    "evaluates the LinearSVC hyperplane margin, converts the margin into a sigmoid-calibrated probability, "
                    "and applies the validation-tuned threshold; and (2) the Independent Fraud Rule Engine, which inspects "
                    "raw text and contact metadata across nine risk categories (advance payment, registration fee, training "
                    "fee, equipment deposit, urgency language, unrealistic income, free webmail/unofficial chat, suspicious "
                    "domain/mismatch, and missing company info). Rule warnings enrich user transparency but never override "
                    "or mutate the SVM classification."
                ],
            ),
            (
                "IX. LINEAR SVM CLASSIFICATION & CALIBRATION",
                [
                    "The primary classifier is Scikit-learn's LinearSVC configured with L2 regularization (C=1.0), "
                    "max_iter=10000, random_state=42, and class_weight='balanced', which automatically scales class "
                    "penalties inversely proportional to class frequencies to counter the 19.65:1 imbalance [6], [9]. Given "
                    "a feature vector x, LinearSVC computes the signed decision score f(x) = w^T x + b. Because raw margins "
                    "are not probabilities, Platt sigmoid calibration is fitted strictly on the held-out validation split "
                    "using CalibratedClassifierCV(FrozenEstimator(LinearSVC), method='sigmoid') [3], mapping f(x) to "
                    "calibrated posterior probability P(y=1|x) = 1 / (1 + exp(A f(x) + B)).",
                    "Next, candidate classification thresholds across [0.10, 0.90] (step 0.005) are swept strictly on "
                    "validation probabilities to maximize fraudulent-class F1-score. The sweep selects threshold tau = "
                    f"{thresh['classification_threshold']:.4f}, improving validation fraudulent F1 from 0.8765 (at default "
                    "0.50) to 0.8907 (precision 0.9565, recall 0.8333) without inspecting the test set."
                ],
            ),
            (
                "X. EXPERIMENTAL SETUP",
                [
                    "All experiments were executed in Python 3 using Scikit-learn, SciPy, and Pandas on the identical "
                    f"train ({splits['train_records']:,}), validation ({splits['validation_records']:,}), and test "
                    f"({splits['test_records']:,}) partitions. Three baselines were trained on the same training split for "
                    "fair comparison: (1) Majority Class Classifier (DummyClassifier), (2) Balanced TF-IDF + Logistic "
                    "Regression (C=1.0, max_iter=1000), and (3) Balanced TF-IDF + Random Forest (150 trees, max_depth=40, "
                    "min_samples_leaf=2). Feature extraction completed in "
                    f"{timings['feature_extraction']:.2f} s, LinearSVC training in {timings['linear_svm_training']:.2f} s, "
                    f"calibration and threshold search in {timings['calibration_and_thresholding']:.2f} s, and batch test "
                    f"inference across all 2,706 test records in {timings['test_prediction_total']:.4f} s "
                    f"({primary['avg_prediction_ms_per_record']:.4f} ms per posting)."
                ],
            ),
            (
                "XI. MODEL EVALUATION",
                [
                    "Because accuracy is dominated by the 94.97% legitimate test majority, evaluation emphasizes minority-class "
                    "metrics: Precision (TP / (TP + FP)), Recall (TP / (TP + FN)), F1-score (harmonic mean of precision and "
                    "recall), Precision-Recall Area Under Curve (PR-AUC), ROC-AUC, and full confusion-matrix counts (TP, TN, "
                    "FP, FN) [8]. On the 2,706 held-out test records (2,570 legitimate, 136 fraudulent), every baseline and "
                    "the proposed calibrated Linear SVM were evaluated once."
                ],
            ),
            (
                "XII. RESULTS AND DISCUSSION",
                [
                    f"Table I summarizes test-set performance across all four models. The Majority Class Baseline achieves "
                    f"{comp[0]['accuracy']*100:.2f}% accuracy but 0.0000 recall and 0.0000 F1-score, confirming the "
                    "inadequacy of accuracy alone. TF-IDF + Random Forest attains high precision (0.9663) but suffers lower "
                    "recall (0.6324; F1 = 0.7644; PR-AUC = 0.8385). TF-IDF + Logistic Regression improves recall to 0.8529 "
                    "and PR-AUC to 0.9199, but generates 28 false positives (precision 0.8056, F1 = 0.8286).",
                    f"The proposed Hybrid TF-IDF + Structured Features + Calibrated Linear SVM achieves the strongest "
                    f"overall balance: {primary['accuracy']*100:.2f}% accuracy, {primary['precision']*100:.2f}% precision, "
                    f"{primary['recall']*100:.2f}% recall, {primary['f1_score']*100:.2f}% F1-score, {primary['pr_auc']:.4f} "
                    f"PR-AUC, and {primary['roc_auc']:.4f} ROC-AUC. Its confusion matrix records TN = {primary['true_negative']:,}, "
                    f"FP = {primary['false_positive']}, FN = {primary['false_negative']}, and TP = {primary['true_positive']}. "
                    "Adding the nine structured features and character n-grams together with validation-calibrated thresholding "
                    "reduces false positives nearly tenfold compared to Logistic Regression (3 vs. 28) while maintaining "
                    "strong scam detection.",
                    "Error analysis highlights the operational distinction between false positives and false negatives: "
                    "the 3 false positives represent legitimate listings with sparse corporate profiles or urgent wording, "
                    "which merely trigger precautionary manual verification. Conversely, the 29 false negatives represent "
                    "deceptive ads that closely imitate professional corporate prose without overt payment text; combining "
                    "the calibrated ML score with the independent rule-based audit mitigates candidate exposure when "
                    "postings include external contact anomalies or missing metadata."
                ],
            ),
            (
                "XIII. WEB APPLICATION IMPLEMENTATION",
                [
                    "The trained artifacts (Word TF-IDF, Char TF-IDF, MaxAbsScaler, LinearSVC, CalibratedClassifierCV, and "
                    "threshold configuration) are persisted with Joblib and served through a multi-page Streamlit application "
                    "named RemoteGuard AI. The interface features a dark-navy enterprise security layout (#101827 background, "
                    "#172338 surface cards, #4F83CC accents) across dedicated modules: Home Dashboard, Job Fraud Detection "
                    "(single-ad form, sample loaders, Low/Moderate/High risk stratification, feature weight explanations, "
                    "independent rule warnings, batch CSV screening, and PDF/CSV downloads), Fraud Analysis, Dataset "
                    "Explorer, Model Performance, and About Project. Automated Pytest suites (16 tests) verify dataset "
                    "schema integrity, preprocessing consistency, nine-feature extraction, rule warnings, inference, and "
                    "report export."
                ],
            ),
            (
                "XIV. LIMITATIONS AND FUTURE SCOPE",
                [
                    "Limitations: (1) EMSCAD was collected between 2012 and 2014 and contains masked contact tokens "
                    "(#URL#, #EMAIL#, #PHONE#), so emerging scam tactics (e.g., AI-polished phishing text or cryptocurrency "
                    "tasks) require ongoing dataset updates; (2) sparse legitimate startup postings lacking company logos "
                    "may occasionally receive elevated risk scores; and (3) statistical text analysis cannot verify "
                    "corporate legal registration or live domain ownership. Future work will integrate live WHOIS/DNS "
                    "domain-age verification, periodic drift monitoring, multilingual job-scam corpora, and structured "
                    "user-feedback loops."
                ],
            ),
            (
                "XV. CONCLUSION",
                [
                    "RemoteGuard AI demonstrates that traditional, interpretable machine learning—specifically hybrid "
                    "word-and-character TF-IDF fused with nine domain-engineered recruitment features and a sigmoid-calibrated "
                    "Linear SVM—achieves high precision (97.27%), strong F1-score (86.99%), and 0.9367 PR-AUC on the "
                    "imbalanced EMSCAD benchmark without relying on computationally heavy deep learning or opaque generative "
                    "models. Coupled with an independent nine-rule heuristic warning system and a production-ready Streamlit "
                    "platform, the system serves as an effective, transparent preliminary screening aid for online job seekers."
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
                "Fig. 4. Validation-set threshold sweep selecting operating cutoff 0.5550 (validation F1 = 0.8907).",
            )
        elif sec_title == "XII. RESULTS AND DISCUSSION":
            comp_rows = [
                [
                    r["model_name"].replace("Proposed Hybrid TF-IDF + Structured + Linear SVM", "Proposed Hybrid Linear SVM"),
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
                "TABLE II. CONFUSION MATRIX FOR CALIBRATED LINEAR SVM (THRESHOLD = 0.5550)",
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
                "Fig. 7. Precision-Recall curves on the held-out test set (Proposed PR-AUC = 0.9367).",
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
                "Fig. 4. Validation threshold optimization curve (selected cutoff = 0.5550).",
            )
        elif sec_title == "XII. RESULTS AND DISCUSSION":
            comp_rows = [
                [
                    r["model_name"].replace("Proposed Hybrid TF-IDF + Structured + Linear SVM", "Proposed Hybrid SVM"),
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
                "TABLE II. CONFUSION MATRIX (CALIBRATED LINEAR SVM)",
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
                "Fig. 7. Precision-Recall curves (Proposed PR-AUC = 0.9367).",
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

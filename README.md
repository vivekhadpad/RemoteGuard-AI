# RemoteGuard AI

**Machine Learning-Based Detection of Fraudulent Job Advertisements Using Hybrid TF-IDF, Structured Features, and Calibrated Linear SVM**

> **Academic Context:** Individual M.Tech Data Science Mini-Project for *Data Mining and Pattern Recognition* (Submission Deadline: 21 December 2026).

---

## 1. Abstract & Project Overview

**RemoteGuard AI** is a preliminary recruitment-security screening platform designed to help job seekers identify potentially fraudulent online and remote job advertisements. The system relies strictly on traditional, interpretable machine learning—combining Word-level TF-IDF, Character-level TF-IDF, and nine domain-engineered recruitment indicators with a class-weighted **Linear Support Vector Machine (`LinearSVC`)** calibrated via validation-set sigmoid Platt scaling. In parallel, an independent nine-category heuristic rule engine highlights payment fees, urgency lures, free-webmail contacts, suspicious domains, and incomplete corporate metadata without altering the statistical classifier's prediction.

> **Responsible Use Notice:** RemoteGuard AI is a preliminary screening tool, **not** an employer authentication system. A *Likely Legitimate* score reflects statistical similarity to legitimate postings in EMSCAD and does not guarantee job safety or verify corporate registration.

---

## 2. Problem Statement

Online recruitment fraud—such as advance registration fees, paid training scams, counterfeit equipment-deposit checks, and credential phishing—disproportionately targets remote job applicants. Automated detection is challenging because fraudulent postings constitute only **4.84%** of real-world job boards (19.65:1 imbalance in EMSCAD) and frequently imitate professional job descriptions. Standard accuracy metrics are misleading under extreme imbalance, and uncalibrated SVM margins cannot be interpreted directly as probabilities.

---

## 3. Objectives

1. Validate, clean, and explore the authentic **Employment Scam Aegean Dataset (EMSCAD)** (`17,880` postings).
2. Engineer a leakage-free hybrid sparse feature representation combining Word TF-IDF (`1–2` n-grams), Character TF-IDF (`3–4` n-grams), and `9` MaxAbs-scaled domain features.
3. Train and compare **Majority Baseline**, **TF-IDF + Logistic Regression**, **TF-IDF + Random Forest**, and **Hybrid Linear SVM** on identical held-out test partitions.
4. Calibrate `LinearSVC` margins via validation-set sigmoid calibration (`CalibratedClassifierCV`) and optimize the decision threshold on validation data for fraudulent-class F1-score.
5. Build an independent 9-category fraud warning engine separated from ML inference.
6. Deliver an enterprise-grade **Streamlit** application supporting single-ad scanning, batch CSV screening, PDF/CSV report downloads, and interactive dataset/model exploration.

---

## 4. Dataset Source & Setup

- **Dataset:** Employment Scam Aegean Dataset (EMSCAD)
- **URL:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Records:** `17,880` total (`17,014` legitimate `0`, `866` fraudulent `1`, `4.84%` positive class, `18` columns)
- **Duplicates:** `0` exact row duplicates; `281` content-identical rows ignoring `job_id` (handled via content-hash grouped stratified splitting so duplicates never span train/val/test).

### Dataset Acquisition Instructions

If `Dataset/fake_job_postings.csv` (or `dataset/fake_job_postings.csv`) is not present:
1. Download `fake_job_postings.csv` from the Kaggle URL above.
2. Place it inside the `dataset/` (or `Dataset/`) directory at the project root.
3. Run `python -m src.data_loader` to validate the schema and statistics.

---

## 5. Technologies Used

- **Programming:** Python 3, Pandas, NumPy, SciPy (sparse CSR matrices)
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `MaxAbsScaler`, `LinearSVC`, `CalibratedClassifierCV`, `LogisticRegression`, `RandomForestClassifier`, `DummyClassifier`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Interface & Reporting:** Streamlit, Custom CSS, ReportLab (PDF export)
- **Model Persistence & Testing:** Joblib, Pytest
- **Academic Deliverables:** `python-docx`, `python-pptx`, ReportLab

*(Strictly traditional ML: zero neural networks, TensorFlow, PyTorch, or generative AI/LLM APIs.)*

---

## 6. Methodology & System Architecture

1. **Leakage-Safe Splitting:** Content-hash grouped stratified split (`70%` train = `12,595` | `15%` validation = `2,579` | `15%` test = `2,706`).
2. **Deterministic Preprocessing:** Drops `job_id`, strips HTML tags while preserving currency (`$`, `£`, `€`, `₹`) and contact tokens, handles missing values, and merges `title`, `company_profile`, `description`, `requirements`, and `benefits`.
3. **Hybrid Feature Fusion (`45,009` dimensions):**
   - Word TF-IDF (`25,000` features, unigrams + bigrams, `sublinear_tf=True`)
   - Character TF-IDF (`20,000` features, `analyzer='char'`, 3–4 grams)
   - Nine Structured Features (`has_company_logo`, `has_questions`, `telecommuting`, `has_salary`, `has_requirements`, `desc_length`, `has_suspicious_contact`, `has_fee_pattern`, `has_urgency_pattern`) scaled via `MaxAbsScaler`.
4. **Classification & Calibration:** `LinearSVC(class_weight='balanced', C=1.0, max_iter=10000)` calibrated strictly on validation data using sigmoid Platt scaling. Threshold optimization on validation data selects **`0.5550`** (maximizing validation fraudulent-class F1 = `0.8907`).
5. **Independent Rule Engine:** Checks 9 warning categories (advance payment, registration/security fee, training fee, equipment deposit, urgency language, unrealistic income, free-webmail/chat contact, suspicious domain/mismatch, incomplete company info).

---

## 7. Experimental Results (Held-Out Test Set, N = 2,706)

| Model | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 0.9497 | 0.0000 | 0.0000 | 0.0000 | 0.0503 | 0.5000 |
| TF-IDF + Logistic Regression | 0.9823 | 0.8056 | 0.8529 | 0.8286 | 0.9199 | 0.9927 |
| TF-IDF + Random Forest | 0.9804 | 0.9663 | 0.6324 | 0.7644 | 0.8385 | 0.9823 |
| **Proposed Hybrid + Calibrated Linear SVM** | **0.9882** | **0.9727** | **0.7868** | **0.8699** | **0.9367** | **0.9947** |

**Confusion Matrix (Calibrated Linear SVM at Threshold 0.5550):**
- True Negatives (`TN`): **2,567** | False Positives (`FP`): **3**
- False Negatives (`FN`): **29** | True Positives (`TP`): **107**

---

## 8. Project Folder Structure

```text
Project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── Dataset/
│   └── fake_job_postings.csv
├── assets/
│   └── style.css
├── models/
│   ├── word_tfidf.pkl
│   ├── char_tfidf.pkl
│   ├── structured_scaler.pkl
│   ├── linear_svm.pkl
│   ├── calibrated_model.pkl
│   ├── threshold.json
│   └── model_metadata.json
├── notebooks/
│   └── model_experiment.ipynb
├── pages/
│   ├── 1_Job_Scanner.py
│   ├── 2_Fraud_Analysis.py
│   ├── 3_Dataset_Explorer.py
│   ├── 4_Model_Performance.py
│   └── 5_About.py
├── paper/
│   ├── RemoteGuard_AI_IEEE_Research_Paper.docx
│   └── RemoteGuard_AI_IEEE_Research_Paper.pdf
├── presentation/
│   ├── RemoteGuard_AI_Presentation.pptx
│   └── presentation_script.md
├── reports/
│   ├── figures/
│   ├── screenshots/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── model_metrics.json
├── src/
│   ├── __init__.py
│   ├── calibration.py
│   ├── data_loader.py
│   ├── diagrams.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── fraud_rules.py
│   ├── generate_paper.py
│   ├── generate_presentation.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── ui_utils.py
└── tests/
    ├── test_features.py
    ├── test_fraud_rules.py
    ├── test_model.py
    └── test_preprocessing.py
```

---

## 9. Installation & Execution (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Validate dataset & generate EDA figures
python -m src.data_loader
python -m src.eda

# 4. Train models, calibrate LinearSVC, optimize threshold, and evaluate
python -m src.train_model

# 5. Run unit and functional test suite
pytest -v

# 6. Launch the Streamlit web application
streamlit run app.py
```

---

## 10. GitHub & Streamlit Community Cloud Deployment

### GitHub Upload Instructions
`.gitignore` excludes `venv/`, `__pycache__/`, and `Dataset/*.csv` (the 50 MB raw EMSCAD CSV should not be committed directly).

```powershell
git init
git add .
git commit -m "Initial commit: RemoteGuard AI individual M.Tech mini-project"
git branch -M main
git remote add origin https://github.com/<your-username>/RemoteGuard-AI.git
git push -u origin main
```

### Streamlit Community Cloud Deployment
1. Push the repository (including `app.py`, `pages/`, `src/`, `assets/`, `requirements.txt`, `reports/model_metrics.json`, and `models/*.pkl` if within GitHub's 100 MB file limit—or use Git LFS / run `python -m src.train_model` during setup).
2. Connect your GitHub repository at https://share.streamlit.io.
3. Set the main file path to `app.py` and Python version to `3.11+`.
4. Deploy and verify that all six pages load using the persisted `models/` bundle.

---

## 11. Limitations & Future Scope

- **Historical Corpus:** EMSCAD spans postings from 2012–2014 with masked contact tokens (`#URL#`, `#EMAIL#`, `#PHONE#`). Modern phishing patterns require periodic retraining.
- **Startup Metadata Sparsity:** Legitimate small companies without logos or detailed profiles may occasionally receive elevated risk scores.
- **Future Enhancements:** Live WHOIS/DNS domain-age verification, multilingual job-scam datasets, and human-in-the-loop drift monitoring.

---

## 12. References

1. S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, "Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset," *Future Internet*, vol. 9, no. 1, p. 6, 2017.
2. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," *Advances in Large Margin Classifiers*, MIT Press, pp. 61–74, 1999.
4. G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.
5. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
6. T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, 2015.

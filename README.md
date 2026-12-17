# RemoteGuard AI

**Machine Learning-Based Detection of Fraudulent Job Advertisements Using Hybrid TF-IDF, Structured Features, and Calibrated Linear SVM**

> **Course:** M.Tech Data Science — *Data Mining and Pattern Recognition*  
> **Repository:** https://github.com/vivekhadpad/RemoteGuard-AI

---

## 1. Overview & Motivation

I developed **RemoteGuard AI** as an individual preliminary recruitment-security screening platform to help job seekers identify potentially fraudulent online and remote job advertisements. Rather than relying on opaque deep-learning models or generative APIs, I built the entire pipeline using classical, interpretable machine learning—combining Word-level TF-IDF, Character-level TF-IDF, and nine domain-engineered recruitment indicators with a class-weighted **Linear Support Vector Machine (`LinearSVC`)** calibrated via validation-set sigmoid Platt scaling. Alongside the classifier, I implemented an independent nine-category heuristic rule engine that surfaces payment fees, urgency lures, free-webmail contacts, suspicious domains, and incomplete corporate metadata without overriding the statistical prediction.

> **Responsible Use Notice:** RemoteGuard AI is a preliminary screening aid, **not** an employer authentication system. A *Likely Legitimate* classification reflects statistical similarity to legitimate postings in EMSCAD and does not guarantee job safety or verify corporate registration.

---

## 2. Problem Statement

Online recruitment fraud—including advance registration fees, paid training scams, counterfeit equipment-deposit checks, and credential phishing—disproportionately affects remote job applicants. Detecting these listings automatically is difficult because fraudulent advertisements make up only **4.84%** of real-world postings in EMSCAD (a `19.65:1` class imbalance) and often imitate legitimate corporate phrasing. Relying on raw accuracy alone hides poor minority-class detection, and raw SVM decision margins cannot be directly interpreted as risk probabilities.

---

## 3. What I Built

1. **Leakage-Free Data Validation & EDA:** Validated and explored the authentic **Employment Scam Aegean Dataset (EMSCAD)** (`17,880` postings), identified `281` content-level duplicates, and generated `10` exploratory visualizations in `reports/figures/`.
2. **Hybrid Sparse Feature Pipeline (`45,009` features):** Combined Word TF-IDF (`1–2` n-grams, `25,000` dims), Character TF-IDF (`3–4` n-grams, `20,000` dims), and `9` `MaxAbsScaler`-scaled domain features in a shared module used identically during training and inference.
3. **Controlled Baseline Benchmarking:** Trained and evaluated a Majority Class Baseline, TF-IDF + Logistic Regression, TF-IDF + Random Forest, and my proposed Hybrid Linear SVM on an identical `15%` held-out test set (`2,706` records).
4. **Sigmoid Calibration & Validation Thresholding:** Calibrated `LinearSVC` margins on the `15%` validation split (`2,579` records) via Platt scaling (`CalibratedClassifierCV`) and selected threshold **`0.5550`** to maximize validation fraudulent-class F1-score (`0.8907`) without touching the test set.
5. **Independent 9-Category Rule Engine:** Implemented transparent heuristic warnings for advance payments, registration/training/equipment fees, urgency pressure, unrealistic pay, free-webmail/chat contacts, domain mismatches, and sparse company profiles.
6. **Interactive Web Application & Academic Deliverables:** Built a dark-navy multi-page **Streamlit** platform supporting single-ad scanning, batch CSV screening, PDF/CSV report downloads, an automated `16`-test `pytest` suite, an IEEE two-column research paper (DOCX & PDF), and a `14`-slide presentation with speaker script.

---

## 4. Dataset (EMSCAD)

- **Source:** Employment Scam Aegean Dataset (EMSCAD) — https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Dimensions:** `17,880` records × `18` columns (`17,014` legitimate `0`, `866` fraudulent `1`, `4.84%` fraud rate)
- **Duplicate Handling:** `0` exact row duplicates; `281` content-identical rows ignoring `job_id`. I grouped rows by MD5 content hash prior to stratified splitting (`70%` train = `12,595` | `15%` val = `2,579` | `15%` test = `2,706`) so duplicate advertisements never span training, validation, and testing partitions.

*(Because the raw CSV is `~50 MB`, `Dataset/fake_job_postings.csv` is excluded from Git via `.gitignore`; `src/data_loader.py` validates it locally and prints download instructions if missing.)*

---

## 5. Technology Stack

- **Language & Data:** Python 3, Pandas, NumPy, SciPy (sparse CSR matrices)
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `MaxAbsScaler`, `LinearSVC`, `CalibratedClassifierCV`, `LogisticRegression`, `RandomForestClassifier`, `DummyClassifier`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web App & Export:** Streamlit, Custom CSS, ReportLab (PDF report generation)
- **Persistence & Testing:** Joblib, Pytest

*(Strictly traditional ML — no deep learning, TensorFlow, PyTorch, or generative LLM APIs.)*

---

## 6. Experimental Results (Held-Out Test Set, N = 2,706)

| Model | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 0.9497 | 0.0000 | 0.0000 | 0.0000 | 0.0503 | 0.5000 |
| TF-IDF + Logistic Regression | 0.9823 | 0.8056 | 0.8529 | 0.8286 | 0.9199 | 0.9927 |
| TF-IDF + Random Forest | 0.9804 | 0.9663 | 0.6324 | 0.7644 | 0.8385 | 0.9823 |
| **Proposed Hybrid + Calibrated Linear SVM** | **0.9882** | **0.9727** | **0.7868** | **0.8699** | **0.9367** | **0.9947** |

- **Confusion Matrix (Threshold `0.5550`):** `TN = 2,567` | `FP = 3` | `FN = 29` | `TP = 107`
- **Inference Speed:** `0.0627 s` across all `2,706` test postings (`0.0232 ms/record`)
- **Automated Tests:** `16/16` unit and functional `pytest` cases passed (`4.52 s`)

---

## 7. Application Screenshots

| Home Dashboard | Job Scanner | Model Performance |
| :---: | :---: | :---: |
| ![Home Dashboard](reports/screenshots/01_home_dashboard.png) | ![Job Scanner](reports/screenshots/02_job_scanner.png) | ![Model Performance](reports/screenshots/03_model_performance.png) |

---

## 8. Project Structure

```text
RemoteGuard-AI/
├── app.py                              # Home Dashboard
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml
├── Dataset/.gitkeep                    # Place fake_job_postings.csv here for retraining/EDA
├── assets/style.css                    # Custom dark-navy enterprise UI theme
├── models/                             # Saved TF-IDF vectorizers, scaler, LinearSVC, calibrated model & threshold
├── notebooks/model_experiment.ipynb    # Reproducible experiment notebook
├── pages/                              # Multi-page Streamlit modules (Scanner, Fraud Analysis, Explorer, Performance, About)
├── paper/                              # IEEE two-column DOCX & PDF research paper
├── presentation/                       # 14-slide PPTX & speaker script
├── reports/                            # Saved metrics JSON, classification report, EDA plots & screenshots
├── src/                                # Modular data, preprocessing, feature, calibration, rule & training code
└── tests/                              # Pytest unit & integration suite
```

---

## 9. Running Locally (Windows PowerShell)

The pre-trained `models/` bundle is included in the repository, so the web application runs out of the box:

```powershell
git clone https://github.com/vivekhadpad/RemoteGuard-AI.git
cd RemoteGuard-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Launch the Streamlit app
streamlit run app.py

# Run the test suite
pytest -v
```

To regenerate EDA charts and retrain all models from scratch (requires `Dataset/fake_job_postings.csv`):

```powershell
python -m src.eda
python -m src.train_model
```

---

## 10. Limitations & Future Scope

- **Historical Corpus:** EMSCAD spans 2012–2014 postings with masked tokens (`#URL#`, `#EMAIL#`, `#PHONE#`), so periodic retraining on newer job scams is needed for production use.
- **Startup Metadata Sparsity:** Legitimate small companies without logos or detailed profiles can occasionally trigger higher risk scores.
- **Future Work:** Live WHOIS/DNS domain-age checks, multilingual recruitment scam support, and human-in-the-loop drift monitoring.

---

## 11. References

1. S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, "Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset," *Future Internet*, vol. 9, no. 1, p. 6, 2017.
2. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," *Advances in Large Margin Classifiers*, MIT Press, pp. 61–74, 1999.
4. G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.
5. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
6. T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, 2015.

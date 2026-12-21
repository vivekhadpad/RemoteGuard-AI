# RemoteGuard AI — Data Mining M.Tech Mini Project

**Machine Learning-Based Detection of Fraudulent Job Advertisements Using Structured Features, Categorical Metadata, and Calibrated Linear SVM**

> **Project Type:** M.Tech Mini Project (*Data Mining & Pattern Recognition*)  
> **Program:** M.Tech Data Science  
> **Repository:** https://github.com/vivekhadpad/RemoteGuard-AI

---

## 1. Overview & Motivation

I built **RemoteGuard AI** as a preliminary recruitment-security screening app to help job seekers flag suspicious online and remote job listings. Instead of NLP vectorizers (TF-IDF), deep neural networks, or LLM APIs, the pipeline uses classical, interpretable tabular machine learning: nine recruitment metadata and pattern-indicator features combined with one-hot encoded categorical metadata (`employment_type`, `required_experience`, `required_education`, `industry`, and `function`), paired with a class-weighted **Linear Support Vector Machine (`LinearSVC`)** calibrated via validation-set sigmoid Platt scaling. Alongside the classifier, a separate nine-category rule engine points out payment fees, urgency lures, free-webmail contacts, suspicious domains, and missing company details without altering the SVM prediction.

> **Responsible Use Notice:** RemoteGuard AI is a preliminary screening aid, **not** an employer authentication system. A *Likely Legitimate* classification reflects statistical similarity to legitimate postings in EMSCAD and does not guarantee job safety or verify corporate registration.

---

## 2. Problem Statement

Online recruitment fraud (such as advance registration fees, paid training scams, fake equipment-deposit checks, and credential phishing) disproportionately targets remote job applicants. Detecting these listings automatically is hard because fraudulent ads represent only **4.84%** of EMSCAD postings (a `19.65:1` class imbalance) and often copy professional job wording. Raw accuracy hides poor minority-class detection, and raw SVM decision margins cannot be read directly as risk probabilities.

---

## 3. What I Built

1. **Leakage-Free Data Validation & EDA:** Validated and explored the authentic **Employment Scam Aegean Dataset (EMSCAD)** (`17,880` postings), identified `281` content-level duplicates, and generated `10` exploratory visualizations in `reports/figures/`.
2. **Structured + Categorical Feature Pipeline (`203` features):** Combined `194` one-hot encoded categorical metadata features (`employment_type`, `required_experience`, `required_education`, `industry`, `function`) and `9` `MaxAbsScaler`-scaled domain features in a shared module used identically during training and inference.
3. **Controlled Baseline Benchmarking:** Trained and evaluated a Majority Class Baseline, Logistic Regression, Random Forest, and my proposed Calibrated Linear SVM on the exact same `203` features and identical `15%` held-out test set (`2,706` records).
4. **Sigmoid Calibration & Validation Thresholding:** Calibrated `LinearSVC` margins on the `15%` validation split (`2,579` records) via Platt scaling (`CalibratedClassifierCV`) and selected threshold **`0.1850`** to maximize validation fraudulent-class F1-score (`0.4792`) without touching the test set.
5. **Independent 9-Category Rule Engine:** Implemented transparent heuristic warnings for advance payments, registration/training/equipment fees, urgency pressure, unrealistic pay, free-webmail/chat contacts, domain mismatches, and sparse company profiles.
6. **Interactive Web Application & Academic Deliverables:** Built a dark-navy multi-page **Streamlit** platform supporting single-ad scanning, batch CSV screening, PDF/CSV report downloads, an automated `16`-test `pytest` suite, an IEEE two-column research paper (DOCX & PDF), and a `14`-slide presentation with speaker script.

---

## 4. Dataset (EMSCAD)

- **Source:** Employment Scam Aegean Dataset (EMSCAD): https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Dimensions:** `17,880` records × `18` columns (`17,014` legitimate `0`, `866` fraudulent `1`, `4.84%` fraud rate)
- **Duplicate Handling:** `0` exact row duplicates; `281` content-identical rows ignoring `job_id`. I grouped rows by MD5 content hash prior to stratified splitting (`70%` train = `12,595` | `15%` val = `2,579` | `15%` test = `2,706`) so duplicate advertisements never span training, validation, and testing partitions.

*(Because the raw CSV is `~50 MB`, `Dataset/fake_job_postings.csv` is excluded from Git via `.gitignore`; `src/data_loader.py` validates it locally and prints download instructions if missing.)*

---

## 5. Technology Stack

- **Language & Data:** Python 3, Pandas, NumPy, SciPy (sparse CSR matrices)
- **Machine Learning:** Scikit-learn (`OneHotEncoder`, `MaxAbsScaler`, `LinearSVC`, `CalibratedClassifierCV`, `LogisticRegression`, `RandomForestClassifier`, `DummyClassifier`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web App & Export:** Streamlit, Custom CSS, ReportLab (PDF report generation)
- **Persistence & Testing:** Joblib, Pytest

*(Classical tabular ML only: no NLP TF-IDF vectorizers, deep learning, TensorFlow, PyTorch, or generative LLM APIs.)*

---

## 6. Experimental Results (Held-Out Test Set, N = 2,706)

| Model | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 0.9497 | 0.0000 | 0.0000 | 0.0000 | 0.0503 | 0.5000 |
| Logistic Regression | 0.8208 | 0.2007 | 0.8603 | 0.3255 | 0.3580 | 0.9112 |
| Random Forest | 0.9146 | 0.3529 | 0.8382 | 0.4967 | 0.7120 | 0.9588 |
| **Proposed Calibrated Linear SVM** | **0.9368** | **0.4084** | **0.5735** | **0.4771** | **0.3413** | **0.9126** |

- **Confusion Matrix (Threshold `0.1850`):** `TN = 2,457` | `FP = 113` | `FN = 58` | `TP = 78`
- **Inference Speed:** `0.0010 s` across all `2,706` test postings (`0.0004 ms/record`)
- **Automated Tests:** `16/16` unit and functional `pytest` cases passed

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
├── models/                             # Saved categorical encoder, scaler, LinearSVC, calibrated model & threshold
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

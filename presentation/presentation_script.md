# RemoteGuard AI — Slide-by-Slide Presentation Script

Use this script alongside `RemoteGuard_AI_Presentation.pptx` (speaker notes are also embedded inside every slide).

## Slide 1: Title

Good morning everyone. Today I am presenting my individual M.Tech Data Science mini-project titled RemoteGuard AI, developed for the subject Data Mining and Pattern Recognition. The goal of this project is to detect fraudulent job advertisements using traditional, interpretable machine learning—specifically hybrid TF-IDF text features, nine domain-engineered recruitment indicators, and a sigmoid-calibrated Linear SVM.

## Slide 2: Introduction

Remote work has made online job portals essential, but it has also created opportunities for employment scams. Fraudsters ask candidates for advance registration or training fees, use free webmail addresses, and push urgent deadlines. Pattern recognition can screen these listings early by combining text patterns and missing company metadata. Importantly, RemoteGuard AI acts as a preliminary screening tool rather than claiming to verify a company legally.

## Slide 3: Problem Statement

The core problem is classifying job advertisements under severe class imbalance, where only 4.84 percent of EMSCAD listings are fraudulent. A naive model predicting everything as legitimate gets 95 percent accuracy while catching zero scams. Technically, we must also prevent duplicate data leakage, calibrate Linear SVM decision scores into reliable probabilities, and present clear explanations to job seekers.

## Slide 4: Objectives

Our project fulfills six concrete objectives: analyzing and cleaning the real EMSCAD dataset, engineering a hybrid word, character, and structured feature pipeline, benchmarking Linear SVM against three traditional baselines, calibrating probabilities and tuning the threshold strictly on validation data, adding an independent rule engine, and deploying everything in a Streamlit web application.

## Slide 5: Existing System

Manual checking is slow, and simple keyword blocklists are easy for scammers to bypass with spelling variations. On the other hand, deep learning or LLM APIs add heavy cost and lack transparent feature weights. RemoteGuard AI bridges this gap using lightweight classical ML that combines word and character n-grams, structured metadata, and calibrated probability scoring.

## Slide 6: Proposed System

RemoteGuard AI separates statistical prediction from rule-based auditing. First, the hybrid Linear SVM scores the cleaned text and structured metadata and outputs a calibrated fraud probability. In parallel, nine independent heuristic rules highlight specific red flags such as registration fees or free-webmail contacts without altering the SVM score.

## Slide 7: Dataset Description

We use the authentic Employment Scam Aegean Dataset containing 17,880 real job postings and 18 columns. Only 866 postings are fraudulent, giving a 19.65 to 1 imbalance ratio. We also identified significant missingness in salary range and company profile, as well as 281 content-duplicate postings which we grouped during splitting to guarantee zero data leakage.

## Slide 8: Preprocessing and Feature Engineering

Identical preprocessing runs during both training and inference. We combine five text fields, strip HTML while keeping currency and email tokens, and fuse 25,000 word TF-IDF features, 20,000 character TF-IDF features, and nine MaxAbs-scaled structured features. As shown in the chart, fraudulent listings show notably lower logo presence and higher fee and urgency indicators.

## Slide 9: Machine Learning Methodology

To eliminate data leakage, all vectorizers and scalers are fit strictly on the 70 percent training split. We train a balanced LinearSVC classifier, then fit sigmoid probability calibration on the 15 percent validation split. Sweeping candidate thresholds on validation selects 0.5550 to maximize fraudulent-class F1-score, leaving the 15 percent test set completely untouched until final evaluation.

## Slide 10: System Architecture

This architecture diagram shows the end-to-end flow of RemoteGuard AI. User inputs or batch CSV records enter through Streamlit, undergo deterministic cleaning, and pass into the hybrid feature fusion layer and calibrated Linear SVM. Simultaneously, the independent nine-rule heuristic engine audits payments, urgency, domains, and company completeness before generating risk tiers and downloadable CSV or PDF reports.

## Slide 11: Web Application Screenshots

These are live screenshots captured directly from the running RemoteGuard AI Streamlit application: the Home Dashboard summarizing dataset and model metrics, the Job Scanner supporting single and batch CSV screening, and the Model Performance dashboard displaying real evaluation charts and error analysis.

## Slide 12: Experimental Results

On the untouched 2,706-record test set, the Majority Baseline scores 0.0000 F1 despite 94.97% accuracy. Random Forest reaches 0.7644 F1 and Logistic Regression reaches 0.8286 F1 with 28 false positives. Our proposed Hybrid Linear SVM achieves 98.82% accuracy, 97.27% precision, 78.68% recall, 86.99% F1-score, and 0.9367 PR-AUC—reducing false positives to just 3 while detecting 107 of 136 scams.

## Slide 13: Conclusion and Future Scope

In conclusion, RemoteGuard AI proves that well-engineered traditional machine learning delivers strong precision, calibrated probabilities, and fast inference for employment fraud screening. In future work, we plan to integrate live domain-age checks, multilingual corpora, and periodic drift monitoring.

## Slide 14: References

These are the primary academic references and dataset sources used in developing RemoteGuard AI. Thank you for your attention—I am happy to answer any questions.

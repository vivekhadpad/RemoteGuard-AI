# RemoteGuard AI: Slide-by-Slide Presentation Script

Use this script alongside `RemoteGuard_AI_Presentation.pptx` (speaker notes are also embedded inside every slide).

## Slide 1: Title

Good morning everyone. Today I am presenting RemoteGuard AI, a machine-learning system I built for Data Mining and Pattern Recognition. The goal of this work is to detect fraudulent job advertisements using traditional, interpretable tabular machine learning: nine domain-engineered recruitment indicators, one-hot encoded categorical metadata, and a sigmoid-calibrated Linear SVM.

## Slide 2: Introduction

Remote work has made online job portals essential, but it has also created opportunities for employment scams. Fraudsters ask candidates for advance registration or training fees, use free webmail addresses, and push urgent deadlines. Pattern recognition can screen these listings early by combining text patterns and missing company metadata. Importantly, RemoteGuard AI acts as a preliminary screening tool rather than claiming to verify a company legally.

## Slide 3: Problem Statement

The core problem is classifying job advertisements under severe class imbalance, where only 4.84 percent of EMSCAD listings are fraudulent. A naive model predicting everything as legitimate gets 95 percent accuracy while catching zero scams. Technically, we must also prevent duplicate data leakage, calibrate Linear SVM decision scores into reliable probabilities, and present clear explanations to job seekers.

## Slide 4: Objectives

In this project, I completed six core objectives: analyzing and cleaning the real EMSCAD dataset, engineering a structured and categorical metadata feature pipeline, benchmarking Linear SVM against three traditional baselines, calibrating probabilities and tuning the threshold strictly on validation data, adding an independent rule engine, and deploying everything in a Streamlit web application.

## Slide 5: Existing System

Manual checking is slow, and simple keyword blocklists are easy for scammers to bypass with spelling variations. On the other hand, deep learning or LLM APIs add heavy cost and lack transparent feature weights. RemoteGuard AI bridges this gap using lightweight classical tabular ML that combines categorical job metadata, structured indicators, and calibrated probability scoring.

## Slide 6: Proposed System

RemoteGuard AI separates statistical prediction from rule-based auditing. First, the calibrated Linear SVM scores the structured indicators and categorical metadata and outputs a calibrated fraud probability. In parallel, nine independent heuristic rules highlight specific red flags such as registration fees or free-webmail contacts without altering the SVM score.

## Slide 7: Dataset Description

I used the authentic Employment Scam Aegean Dataset containing 17,880 real job postings and 18 columns. Only 866 postings are fraudulent, giving a 19.65 to 1 imbalance ratio. I also identified significant missingness in salary range and company profile, as well as 281 content-duplicate postings which I grouped during splitting to guarantee zero data leakage.

## Slide 8: Preprocessing and Feature Engineering

I implemented identical preprocessing for both training and inference. Missing categorical values are imputed as 'Unspecified' and fused into 194 one-hot encoded metadata columns alongside nine MaxAbs-scaled structured features (203 total, with no NLP TF-IDF vectorization). As the chart shows, fraudulent listings have much lower logo presence and higher fee and urgency indicators.

## Slide 9: Machine Learning Methodology

To eliminate data leakage, I fit the categorical encoder and scaler strictly on the 70 percent training split. I trained a balanced LinearSVC classifier, then fit sigmoid probability calibration on the 15 percent validation split. Sweeping candidate thresholds on validation selected 0.1850 to maximize fraudulent-class F1-score, leaving the 15 percent test set completely untouched until final evaluation.

## Slide 10: System Architecture

This architecture diagram traces the flow of RemoteGuard AI from input to report. User inputs or batch CSV records enter through Streamlit, undergo deterministic cleaning, and pass into the structured & categorical feature layer and calibrated Linear SVM. Simultaneously, the independent nine-rule heuristic engine audits payments, urgency, domains, and company completeness before generating risk tiers and downloadable CSV or PDF reports.

## Slide 11: Web Application Screenshots

These are live screenshots captured directly from the running RemoteGuard AI Streamlit application: the Home Dashboard summarizing dataset and model metrics, the Job Scanner supporting single and batch CSV screening, and the Model Performance dashboard displaying real evaluation charts and error analysis.

## Slide 12: Experimental Results

On the untouched 2,706-record test set, the Majority Baseline scores 0.0000 F1 despite 94.97% accuracy. Logistic Regression reaches 86.03% recall but triggers 466 false positives (0.3255 F1). Random Forest achieves the highest F1 (0.4967) and PR-AUC (0.7120) by capturing non-linear metadata interactions. My calibrated Linear SVM achieves the highest non-trivial accuracy (93.68%) and precision (40.84%) with 113 false positives, 57.35% recall, 0.4771 F1-score, and 0.3413 PR-AUC.

## Slide 13: Conclusion and Future Scope

To wrap up, RemoteGuard AI shows that well-engineered traditional machine learning gives strong precision, calibrated probabilities, and fast inference for employment fraud screening. Next, I plan to add live domain-age checks, multilingual corpora, and periodic drift monitoring.

## Slide 14: References

These are the primary academic references and dataset sources used in developing RemoteGuard AI. Thank you for your attention. I am happy to answer any questions.

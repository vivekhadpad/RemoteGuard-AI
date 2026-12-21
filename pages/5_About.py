"""
Page 6 (Sidebar): About Project, Methodology, Limitations, Future Scope, and References.
"""

import streamlit as st

from src.ui_utils import (
    init_session_state,
    load_custom_css,
    render_disclaimer,
    render_page_header,
)

st.set_page_config(
    page_title="About Project | RemoteGuard AI",
    page_icon="🛡️",
    layout="wide",
)

load_custom_css()
init_session_state()

render_page_header(
    "About RemoteGuard AI",
    "Data Mining M.Tech Mini Project — M.Tech Data Science (Data Mining and Pattern Recognition).",
)

col1, col2 = st.columns(2)
with col1:
    st.markdown(
        """
        <div class="rg-card">
            <h4 style="margin-top:0;">Project Objective &amp; Problem Statement</h4>
            <p style="color:#CBD5E1; line-height:1.6;">
                The rapid shift toward remote and online hiring has increased exposure to employment
                fraud, including advance-fee scams, fake equipment-deposit schemes, and credential
                phishing. Because fraudulent postings constitute a small minority (~4.84%) of online job
                listings, naive classifiers struggle with extreme class imbalance. RemoteGuard AI
                addresses this problem through a lightweight, interpretable structured + categorical
                metadata Linear SVM screening architecture.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="rg-card">
            <h4 style="margin-top:0;">Methodology Overview</h4>
            <ul style="color:#CBD5E1; line-height:1.65;">
                <li><strong>Dataset:</strong> Employment Scam Aegean Dataset (EMSCAD), 17,880 records (17,014 legitimate, 866 fraudulent).</li>
                <li><strong>Leakage-Free Splitting:</strong> 70% Train / 15% Validation / 15% Test with group-aware stratification.</li>
                <li><strong>Feature Engineering:</strong> 9 MaxAbs-scaled domain features fused with one-hot encoded categorical metadata (employment type, experience, education, industry, and function).</li>
                <li><strong>Classification &amp; Calibration:</strong> Class-weighted LinearSVC (C=1.0) calibrated via validation-set sigmoid Platt scaling.</li>
                <li><strong>Explainability:</strong> Linear feature weight contributions paired with an independent 9-rule heuristic warning engine.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="rg-card">
            <h4 style="margin-top:0;">Technology Stack</h4>
            <ul style="color:#CBD5E1; line-height:1.65;">
                <li><strong>Language:</strong> Python 3</li>
                <li><strong>Data Processing:</strong> Pandas, NumPy, SciPy (sparse CSR matrices)</li>
                <li><strong>Machine Learning:</strong> Scikit-learn (OneHotEncoder, MaxAbsScaler, LinearSVC, CalibratedClassifierCV, LogisticRegression, RandomForestClassifier)</li>
                <li><strong>Visualization:</strong> Matplotlib, Seaborn, Plotly</li>
                <li><strong>Web Interface &amp; Export:</strong> Streamlit, Custom CSS, ReportLab PDF</li>
                <li><strong>Persistence &amp; Testing:</strong> Joblib, Pytest</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="rg-card">
            <h4 style="margin-top:0;">Limitations &amp; Future Scope</h4>
            <p style="color:#CBD5E1; line-height:1.55;">
                <strong>Limitations:</strong> EMSCAD represents historical postings (2012–2014) with masked
                URL/email tokens; legitimate startups lacking company profiles or logos may occasionally
                trigger false positives; and statistical classification cannot verify corporate registration
                or live domain ownership.
            </p>
            <p style="color:#CBD5E1; line-height:1.55; margin-bottom:0;">
                <strong>Future Scope:</strong> Incorporating live WHOIS/DNS domain age verification,
                multilingual fraud corpus expansion, periodic concept-drift retraining pipelines, and
                human-in-the-loop moderator feedback.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### Academic References")
st.markdown(
    """
1. S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, "Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset," *Future Internet*, vol. 9, no. 1, p. 6, 2017.
2. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
3. J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," *Advances in Large Margin Classifiers*, MIT Press, pp. 61–74, 1999.
4. G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.
5. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
    """
)

render_disclaimer()

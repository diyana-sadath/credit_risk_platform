"""
app.py -- Streamlit UI for the AI-Powered Credit Risk Platform.

Tabs:
    1. EDA            - Dataset overview and saved charts
    2. Risk Prediction - Single-applicant prediction form + model metrics
    3. Talk to Data    - Natural language → SQL → results + summary

Usage:
    streamlit run app.py
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.rules.derivation import get_business_rules

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

DATA_CSV = os.path.join(PROJECT_ROOT, "data", "application_train.csv")
CHARTS_DIR = os.path.join(PROJECT_ROOT, "notebooks", "charts")
METRICS_PATH = os.path.join(PROJECT_ROOT, "models", "eval_metrics.json")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Platform",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Color Variables & Theme Support (Light Mode Defaults) */
    :root {
        --bg-color: #F7F9FC;
        --card-bg: #FFFFFF;
        --text-color: #1F2937;
        --primary-color: #4F46E5;
        --primary-hover: #4338CA;
        --success-color: #22C55E;
        --warning-color: #F59E0B;
        --danger-color: #EF4444;
        --card-border: #E5E7EB;
        --card-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        --card-hover-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }

    /* Fix/Remove Top Bar Issue in all modes */
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    header {
        visibility: hidden !important;
    }

    /* Global Font & Structure */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: var(--bg-color) !important;
    }

    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: var(--primary-color);
        text-align: center;
        padding: 1.5rem 0 2rem 0;
        letter-spacing: -0.025em;
    }

    /* Clean Card Layout */
    .custom-card {
        background-color: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: var(--card-shadow);
        margin-bottom: 1.5rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .custom-card:hover {
        box-shadow: var(--card-hover-shadow);
    }

    /* Metric cards styling */
    .metric-card {
        background-color: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 14px;
        padding: 1.2rem;
        box-shadow: var(--card-shadow);
        text-align: center;
        border-top: 4px solid var(--primary-color);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
    }
    .metric-card h3 {
        margin: 0;
        font-size: 0.8rem;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-card p {
        margin: 0.4rem 0 0 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--text-color);
    }

    /* Chat bubble styling */
    .chat-bubble {
        padding: 1rem 1.2rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        font-size: 0.95rem;
        box-shadow: var(--card-shadow);
        max-width: 85%;
        line-height: 1.5;
        border: 1px solid var(--card-border);
    }
    .chat-q {
        background-color: rgba(79, 70, 229, 0.08);
        color: var(--primary-color);
        border-bottom-left-radius: 4px;
        margin-left: 0;
    }
    .chat-a {
        background-color: var(--card-bg);
        color: var(--text-color);
        border-bottom-right-radius: 4px;
        margin-left: auto;
    }

    /* Risk Badges */
    .risk-badge {
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.1rem;
        font-weight: 700;
        display: inline-block;
    }
    .risk-low {
        background-color: rgba(34, 197, 94, 0.12);
        color: var(--success-color);
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    .risk-medium {
        background-color: rgba(245, 158, 11, 0.12);
        color: var(--warning-color);
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .risk-high {
        background-color: rgba(239, 68, 68, 0.12);
        color: var(--danger-color);
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    /* Custom Chart Styling inside EDA */
    .chart-container {
        background-color: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: var(--card-shadow);
        margin-bottom: 2rem;
        text-align: center;
    }
    .chart-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 1rem;
        text-align: left;
    }
    .chart-insight {
        font-size: 0.9rem;
        color: var(--primary-color);
        background-color: rgba(79, 70, 229, 0.06);
        padding: 0.6rem 1rem;
        border-radius: 8px;
        margin-top: 0.8rem;
        text-align: left;
        border-left: 4px solid var(--primary-color);
        line-height: 1.4;
    }

    /* Style Streamlit Expanders as clean dashboard cards */
    .stExpander {
        background-color: var(--card-bg) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 12px !important;
        box-shadow: var(--card-shadow) !important;
        margin-bottom: 1rem !important;
    }

    /* Styled buttons */
    div.stButton > button:first-child {
        background-color: var(--primary-color) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.8rem !important;
        font-weight: 600 !important;
        box-shadow: var(--card-shadow) !important;
        transition: background-color 0.2s ease, transform 0.1s ease !important;
        width: 100%;
    }
    div.stButton > button:first-child:hover {
        background-color: var(--primary-hover) !important;
        transform: translateY(-1px);
    }
    div.stButton > button:first-child:active {
        transform: translateY(0);
    }

    /* Scope dark mode CSS strictly under media query to protect light mode */
    @media (prefers-color-scheme: dark) {
        :root {
            --bg-color: #0B1220;
            --card-bg: #111827;
            --text-color: #E5E7EB;
            --card-border: #1F2937;
            --card-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2), 0 2px 4px -1px rgba(0, 0, 0, 0.1);
            --card-hover-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
        }

        /* Keep Text Readability in Dark Mode Only */
        label, .stMarkdown, .stText, p, h1, h2, h3, h4, h5, h6, span, strong, td, th {
            color: #E5E7EB !important;
        }

        /* Secondary text color */
        small, .stCaption, ::placeholder, .metric-card h3 {
            color: #9CA3AF !important;
        }

        /* Input colors */
        input, textarea, select, [data-baseweb="select"] {
            color: #E5E7EB !important;
        }
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">Credit Risk Analytics Platform</div>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_eda, tab_predict, tab_talk, tab_rules = st.tabs([
    "Exploratory Data Analysis",
    "Risk Prediction",
    "Talk to Data",
    "Business Rules",
])

# ===================================================================
# TAB 1 — EDA
# ===================================================================

with tab_eda:
    st.header("Exploratory Data Analysis")

    # Dataset overview
    @st.cache_data
    def load_dataset_shape():
        df = pd.read_csv(DATA_CSV, nrows=0)  # headers only for shape cols
        nrows = sum(1 for _ in open(DATA_CSV, encoding="utf-8")) - 1
        return nrows, len(df.columns), list(df.columns)

    try:
        nrows, ncols, columns = load_dataset_shape()
        col1, col2 = st.columns(2)
        col1.metric("Total Applicants", f"{nrows:,}")
        col2.metric("Features", ncols)
    except FileNotFoundError:
        st.warning(f"Dataset not found: `{DATA_CSV}`")

    st.divider()

    # Charts
    chart_info = [
        ("chart1.png", "Target Distribution (Repaid vs Defaulted)", "Most applicants do not default, indicating strong class imbalance."),
        ("chart2.png", "Top 20 Columns with Highest Missing Values", "Several features have high missingness, requiring careful preprocessing."),
        ("chart3.png", "Income Distribution: Repaid vs Defaulted", "Defaulters tend to have slightly lower median income."),
        ("chart4.png", "Credit Amount Distribution: Repaid vs Defaulted", "Higher credit amounts show increased variability among defaulters."),
        ("chart5.png", "Default Rate by Education Level", "Lower education levels show slightly higher default rates."),
        ("chart6_credit_history.png", "External Credit Score Distributions", "External credit scores (EXT_SOURCE_1/2/3) are the strongest predictors of default. Defaulters score 15–25% lower across all three."),
        ("chart7_repayment_behaviour.png", "Repayment Burden Ratios", "Defaulters show higher credit-to-income ratios, meaning they borrow more relative to income. High repayment burden is a strong early warning signal."),
    ]

    # Center alignment helper column for restricted width charts
    for filename, caption, insight in chart_info:
        path = os.path.join(CHARTS_DIR, filename)
        if os.path.isfile(path):
            st.markdown(f'<div class="chart-container">', unsafe_allow_html=True)
            st.markdown(f'<div class="chart-title">{caption}</div>', unsafe_allow_html=True)
            
            col_l, col_c, col_r = st.columns([1, 8, 1])
            with col_c:
                st.image(path, use_container_width=False, width=700)
            
            st.caption(f"Insight: {insight}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning(f"Chart not found: `{path}`")

# ===================================================================
# TAB 2 — Risk Prediction
# ===================================================================

with tab_predict:
    st.header("Single Applicant Risk Prediction")

    # --- Model Metrics ---
    if os.path.isfile(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        st.subheader("Model Performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            f'<div class="metric-card"><h3>ROC-AUC</h3>'
            f'<p>{metrics["roc_auc"]:.4f}</p></div>',
            unsafe_allow_html=True,
        )
        m2.markdown(
            f'<div class="metric-card"><h3>PR-AUC</h3>'
            f'<p>{metrics["pr_auc"]:.4f}</p></div>',
            unsafe_allow_html=True,
        )
        m3.markdown(
            f'<div class="metric-card"><h3>Accuracy</h3>'
            f'<p>{metrics["classification_report"]["accuracy"]:.2%}</p></div>',
            unsafe_allow_html=True,
        )
        m4.markdown(
            f'<div class="metric-card"><h3>Test Samples</h3>'
            f'<p>{metrics["test_samples"]:,}</p></div>',
            unsafe_allow_html=True,
        )
        st.divider()

    # --- Input Form ---
    st.subheader("Applicant Details")

    col_left, col_right = st.columns(2)

    with col_left:
        amt_income = st.number_input(
            "Annual Income (AMT_INCOME_TOTAL)",
            min_value=0, max_value=50_000_000, value=150_000, step=10_000,
        )
        amt_credit = st.number_input(
            "Credit Amount (AMT_CREDIT)",
            min_value=0, max_value=10_000_000, value=500_000, step=50_000,
        )
        amt_annuity = st.number_input(
            "Annuity Amount (AMT_ANNUITY)",
            min_value=0, max_value=1_000_000, value=25_000, step=1_000,
        )
        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=70,
            value=40,
            help="Applicant age in years",
        )
        days_birth = -age * 365
        years = st.number_input("Years Employed", 0, 40, 5)
        months = st.number_input("Additional Months Employed", 0, 11, 0)

        days_employed = -(years * 365 + months * 30)

    with col_right:
        education = st.selectbox(
            "Education Type",
            options=[
                "Higher education",
                "Secondary / secondary special",
                "Incomplete higher",
                "Lower secondary",
                "Academic degree",
            ],
        )
        own_car = st.selectbox("Owns a Car?", options=["Y", "N"])
        ext1 = st.slider("External Score 1 (EXT_SOURCE_1)", 0.0, 1.0, 0.5, 0.01)
        ext2 = st.slider("External Score 2 (EXT_SOURCE_2)", 0.0, 1.0, 0.5, 0.01)
        ext3 = st.slider("External Score 3 (EXT_SOURCE_3)", 0.0, 1.0, 0.5, 0.01)

    # --- Input Guide ---
    with st.expander("Show Input Guide"):
        st.markdown("""
| Field | Description |
|---|---|
| **AMT_INCOME_TOTAL** | Annual income of the applicant. Higher income = stronger repayment capacity. |
| **AMT_CREDIT** | Total loan amount requested. Higher amount = more risk exposure. |
| **AMT_ANNUITY** | Periodic repayment amount (loan instalment). |
| **AGE** | Applicant age (in years) before application date. |
| **DAYS_EMPLOYED** | Employment duration in days before application (negative = longer employment, more stable). |
| **Education Type** | Highest education level completed by the applicant. |
| **Owns a Car?** | Whether the applicant owns a car (proxy for asset ownership). |
| **EXT_SOURCE 1 / 2 / 3** | Normalized external credit scores from partner bureaus (0–1; higher = better credit history). |
""")

    st.divider()

    # --- Predict ---
    if st.button("Predict Risk", type="primary", use_container_width=True):
        # Encode categorical inputs
        education_mapping = {
            "Higher education": 1,
            "Secondary / secondary special": 4,
            "Incomplete higher": 2,
            "Lower secondary": 3,
            "Academic degree": 0,
        }

        car_mapping = {
            "Y": 1,
            "N": 0,
        }

        applicant = {
            "AMT_INCOME_TOTAL": amt_income,
            "AMT_CREDIT": amt_credit,
            "AMT_ANNUITY": amt_annuity,
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_employed,
            "NAME_EDUCATION_TYPE": education,
            "FLAG_OWN_CAR": own_car,
            "EXT_SOURCE_1": ext1,
            "EXT_SOURCE_2": ext2,
            "EXT_SOURCE_3": ext3,
        }

        try:
            import importlib
            import src.ml.predict as predict_module

            importlib.reload(predict_module)

            with st.spinner("Running prediction..."):
                result = predict_module.predict_risk(applicant)
                explanation = predict_module.explain_prediction(applicant)

            prob = result["probability"]
            band = result["risk_band"]

            st.subheader("Prediction Result")
            css_class = {
                "Low": "risk-low",
                "Medium": "risk-medium",
                "High": "risk-high",
            }.get(band, "risk-medium")
            
            st.markdown(f"""
            <div class="custom-card" style="margin-top: 1rem; margin-bottom: 1rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;">
                    <div>
                        <div style="font-size: 0.85rem; font-weight: 600; color: #6B7280; text-transform: uppercase; letter-spacing: 0.05em;">Default Probability</div>
                        <div style="font-size: 3rem; font-weight: 800; color: var(--text-color); margin: 0.2rem 0 0 0; line-height: 1;">{prob:.4f}</div>
                    </div>
                    <div>
                        <div class="risk-badge {css_class}">Risk Band: {band}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(min(prob, 1.0))

            # --- Explanation ---
            st.divider()
            st.subheader("Why this prediction?")

            try:
                import matplotlib.pyplot as plt

                # Features the user actually provided (for filtering)
                allowed_features = set(applicant.keys())

                all_shap = explanation.get("all_shap", {})
                filtered_shap = {
                    feat: val for feat, val in all_shap.items()
                    if feat in allowed_features
                }

                if filtered_shap:
                    # Sort by absolute value for the chart
                    sorted_pairs = sorted(
                        filtered_shap.items(),
                        key=lambda x: abs(x[1]),
                        reverse=False,  # ascending so largest bar is on top
                    )
                    feat_names = [p[0] for p in sorted_pairs]
                    shap_vals = [p[1] for p in sorted_pairs]
                    bar_colors = [
                        "#e74c3c" if v > 0 else "#2ecc71" for v in shap_vals
                    ]

                    fig_h = max(0.4 * len(feat_names) + 1.5, 3)
                    fig, ax = plt.subplots(figsize=(7, fig_h))
                    ax.barh(feat_names, shap_vals, color=bar_colors, height=0.45)
                    ax.set_title("Feature Impact on Risk Score", fontsize=13, fontweight="bold", pad=12)
                    ax.set_xlabel("SHAP Value", fontsize=10)
                    ax.axvline(x=0, color="#888888", linewidth=0.8, linestyle="--")
                    ax.tick_params(axis="y", labelsize=10)
                    ax.spines[["top", "right"]].set_visible(False)
                    plt.tight_layout(pad=1.0)
                    st.pyplot(fig, use_container_width=False)
                    plt.close(fig)

                    st.caption(
                        "🔴 **Red** = increases default risk \u00a0\u00a0\u00a0"
                        "🟢 **Green** = reduces default risk"
                    )
                else:
                    st.info("No SHAP values available for the provided features.")

                # --- Risk & Protective Factors ---
                st.divider()

                # Filter factor lists to allowed features
                risk_factors = [
                    f for f in explanation.get("risk_factors", [])
                    if f["feature"] in allowed_features
                ]
                protective_factors = [
                    f for f in explanation.get("protective_factors", [])
                    if f["feature"] in allowed_features
                ]

                col_risk, col_protect = st.columns(2)

                with col_risk:
                    st.markdown("### 🔴 Risk Factors")
                    if risk_factors:
                        for f in risk_factors[:3]:
                            st.markdown(f"**{f['feature']}**: `+{f['impact']:.4f}`")
                    else:
                        st.caption("No risk factors among provided features.")

                with col_protect:
                    st.markdown("### 🟢 Protective Factors")
                    if protective_factors:
                        for f in protective_factors[:3]:
                            st.markdown(f"**{f['feature']}**: `-{f['impact']:.4f}`")
                    else:
                        st.caption("No protective factors among provided features.")

                with st.expander("Detailed feature breakdown", expanded=False):
                    if filtered_shap:
                        for rank, (feat, val) in enumerate(reversed(sorted_pairs), 1):
                            direction = "↑ higher risk" if val > 0 else "↓ lower risk"
                            st.markdown(
                                f"**{rank}. {feat}** — "
                                f"contribution: `{val:.4f}` "
                                f"({direction})"
                            )
                    else:
                        st.caption("No details available.")

            except Exception as e_expl:
                st.caption(f"⚠️ Explanation unavailable: {e_expl}")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# ===================================================================
# TAB 3 — Talk to Data
# ===================================================================

with tab_talk:
    st.header("Talk to Your Data")
    st.caption("Ask questions in plain English and get SQL-powered answers.")

    # Session state for chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # --- Input ---
    question = st.text_input(
        "Your question:",
        placeholder="e.g., How many applicants defaulted?",
        key="nl_question",
    )

    if st.button("Ask", type="primary") and question.strip():
        try:
            from src.talk_to_data.nl_to_sql import nl_to_sql
            from src.talk_to_data.query_runner import run_query

            with st.spinner("Generating SQL..."):
                sql = nl_to_sql(question.strip())

            if sql in ("INVALID_QUERY", "UNABLE_TO_QUERY"):
                st.warning(f"Could not generate a valid query: **{sql}**")
                st.session_state.chat_history.append({
                    "question": question,
                    "sql": sql,
                    "summary": f"Could not answer — {sql}",
                    "rows": 0,
                })
            else:
                with st.expander("Generated SQL", expanded=False):
                    st.code(sql, language="sql")

                with st.spinner("Executing query..."):
                    df, summary = run_query(sql)

                if df.empty:
                    st.info(summary)
                else:
                    st.dataframe(df, use_container_width=True)
                    st.markdown(f'<div class="chat-bubble chat-a"><strong>Summary:</strong> {summary}</div>', unsafe_allow_html=True)

                st.session_state.chat_history.append({
                    "question": question,
                    "sql": sql,
                    "summary": summary,
                    "rows": len(df),
                })

        except Exception as exc:
            st.error(f"Error: {exc}")

    # --- Chat History ---
    if st.session_state.chat_history:
        st.divider()
        st.subheader("Chat History")

        for i, entry in enumerate(reversed(st.session_state.chat_history)):
            idx = len(st.session_state.chat_history) - i
            st.markdown(
                f'<div class="chat-bubble chat-q"><strong>Q{idx}:</strong> {entry["question"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="chat-bubble chat-a">{entry["summary"]}</div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"SQL for Q{idx}", expanded=False):
                st.code(entry["sql"], language="sql")



# ===================================================================
# TAB 5 — Business Rules
# ===================================================================

with tab_rules:
    st.header("Derived Business Rules from ML Model")
    st.caption("Rules derived from EDA patterns and model feature importance.")

    rules_df = get_business_rules()
    st.dataframe(rules_df)
    

    st.info(
        "These rules are derived from EDA insights and SHAP feature importance. "
        "They are intended to support — not replace — the ML model's prediction."
    )

    st.divider()
    st.subheader("Key Risk Indicators")

    ind1, ind2, ind3 = st.columns(3)
    with ind1:
        st.markdown(
            '<div class="metric-card"><h3>Primary Risk Indicator</h3>'
            '<p>EXT_SOURCE_2</p></div>',
            unsafe_allow_html=True,
        )
    with ind2:
        st.markdown(
            '<div class="metric-card"><h3>Key Financial Signal</h3>'
            '<p>Credit-to-Income Ratio</p></div>',
            unsafe_allow_html=True,
        )
    with ind3:
        st.markdown(
            '<div class="metric-card"><h3>Strongest Protective Factor</h3>'
            '<p>Stable Employment</p></div>',
            unsafe_allow_html=True,
        )

# Credit Risk Intelligence Platform

> Built for the NeoStats assignment · Python · Streamlit · Groq API

---

## Overview

An end-to-end credit risk assessment platform built on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) dataset. It covers exploratory data analysis, LightGBM default prediction, and a Groq-powered natural language to SQL chatbot. The app lets users interact through a Streamlit interface and is fully containerized with Docker for easy deployment. Includes model explainability (SHAP) and rule-based insights for better interpretability.

---

## Architecture

| Component | Description |
|---|---|
| **Data Pipeline** (`src/data`) | Handles data loading, cleaning, and feature engineering. |
| **EDA** (pandas + matplotlib + seaborn) | Generates and displays analytical charts covering class distribution, missing value profiling, income, credit, and education breakdowns. |
| **ML Model** (LightGBM with `scale_pos_weight`) | Trains a gradient-boosted classifier on 109 engineered features; uses `scale_pos_weight` to handle the imbalanced default/non-default class ratio. |
| **Rule Derivation** (`src/rules/derivation.py`) | Encapsulates business rules derived from EDA insights and SHAP feature importance, returned as a structured DataFrame for UI use. |
| **NL to SQL** (Groq API) | Converts plain-English questions into validated SELECT-only SQL queries against the dataset; strips `<think>` tokens before returning the query. |
| **Result Summarization** (Groq API) | Produces a concise one-line business summary of each query result set. |
| **UI** (Streamlit · 4 tabs) | Tab 1: EDA Dashboard<br>Tab 2: Risk Prediction<br>Tab 3: Talk to Data (NL-SQL chatbot)<br>Tab 4: Business Rules |
| **Deployment** (Docker) | Run `docker-compose up --build` to build the image, mount volumes, and start the app. |

---

## Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd credit_risk_platform
   ```

2. **Add the dataset**

   Download `application_train.csv` from Kaggle and place it in the `data/` folder:
   ```
   https://www.kaggle.com/competitions/home-credit-default-risk/data
   ```
   ```
   credit_risk_platform/
   └── data/
       └── application_train.csv
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Open .env and set your GROQ_API_KEY
   ```

4. **Build and run with Docker**
   ```bash
   docker-compose up --build
   ```

5. **Open the app**
   ```
   http://localhost:8501
   ```

---

## Project Structure

- **`src/data/`**: Data pipeline (loading, cleaning, feature engineering)
- **`src/ml/`**: ML pipeline (training, inference, evaluation)
- **`src/talk_to_data/`**: Natural language to SQL module with validation
- **`src/rules/`**: Rule derivation module
- **`app.py`**: Streamlit UI application
- **`Dockerfile` & `docker-compose.yml`**: Docker deployment setup

---

## Running Without Docker

```bash
pip install -r requirements.txt

python src/data/loader.py
python src/data/preprocessor.py
python src/ml/train.py

streamlit run app.py
```

---

## Model Details

| Property | Value |
|---|---|
| **Algorithm** | LightGBM Classifier |
| **Imbalance strategy** | `scale_pos_weight` (ratio of negatives to positives) |
| **Why LightGBM over SMOTE** | No synthetic data generation, faster training, native handling of class imbalance via built-in weighting |
| **ROC-AUC** | 0.7695 |
| **PR-AUC** | 0.2607 |

**Features used (109 total):**

`SK_ID_CURR`, `NAME_CONTRACT_TYPE`, `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `CNT_CHILDREN`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `NAME_TYPE_SUITE`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `REGION_POPULATION_RELATIVE`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, `FLAG_MOBIL`, `FLAG_EMP_PHONE`, `FLAG_WORK_PHONE`, `FLAG_CONT_MOBILE`, `FLAG_PHONE`, `FLAG_EMAIL`, `OCCUPATION_TYPE`, `CNT_FAM_MEMBERS`, `REGION_RATING_CLIENT`, `REGION_RATING_CLIENT_W_CITY`, `WEEKDAY_APPR_PROCESS_START`, `HOUR_APPR_PROCESS_START`, `REG_REGION_NOT_LIVE_REGION`, `REG_REGION_NOT_WORK_REGION`, `LIVE_REGION_NOT_WORK_REGION`, `REG_CITY_NOT_LIVE_CITY`, `REG_CITY_NOT_WORK_CITY`, `LIVE_CITY_NOT_WORK_CITY`, `ORGANIZATION_TYPE`, `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`, `APARTMENTS_AVG`, `BASEMENTAREA_AVG`, `YEARS_BEGINEXPLUATATION_AVG`, `ELEVATORS_AVG`, `ENTRANCES_AVG`, `FLOORSMAX_AVG`, `LANDAREA_AVG`, `LIVINGAREA_AVG`, `NONLIVINGAREA_AVG`, `APARTMENTS_MODE`, `BASEMENTAREA_MODE`, `YEARS_BEGINEXPLUATATION_MODE`, `ELEVATORS_MODE`, `ENTRANCES_MODE`, `FLOORSMAX_MODE`, `LANDAREA_MODE`, `LIVINGAREA_MODE`, `NONLIVINGAREA_MODE`, `APARTMENTS_MEDI`, `BASEMENTAREA_MEDI`, `YEARS_BEGINEXPLUATATION_MEDI`, `ELEVATORS_MEDI`, `ENTRANCES_MEDI`, `FLOORSMAX_MEDI`, `LANDAREA_MEDI`, `LIVINGAREA_MEDI`, `NONLIVINGAREA_MEDI`, `HOUSETYPE_MODE`, `TOTALAREA_MODE`, `WALLSMATERIAL_MODE`, `EMERGENCYSTATE_MODE`, `OBS_30_CNT_SOCIAL_CIRCLE`, `DEF_30_CNT_SOCIAL_CIRCLE`, `OBS_60_CNT_SOCIAL_CIRCLE`, `DEF_60_CNT_SOCIAL_CIRCLE`, `DAYS_LAST_PHONE_CHANGE`, `FLAG_DOCUMENT_2` through `FLAG_DOCUMENT_21`, `AMT_REQ_CREDIT_BUREAU_HOUR`, `AMT_REQ_CREDIT_BUREAU_DAY`, `AMT_REQ_CREDIT_BUREAU_WEEK`, `AMT_REQ_CREDIT_BUREAU_MON`, `AMT_REQ_CREDIT_BUREAU_QRT`, `AMT_REQ_CREDIT_BUREAU_YEAR`, `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_ANNUITY_RATIO`, `EMPLOYED_BIRTH_RATIO`

---

## Design Choices

- LightGBM chosen for speed and native handling of class imbalance
- `scale_pos_weight` used instead of SMOTE to avoid synthetic data
- SHAP used for transparency in predictions
- Rules extracted to support business interpretability alongside ML

---

## Explainability (SHAP)

- Explainability is integrated within the Risk Prediction workflow.
- Uses `shap.TreeExplainer` for tree-based model explanations
- Shows per-prediction feature impact
- Displays top risk and protective factors
- Visualization: horizontal bar chart (red = increases risk, green = decreases risk)
- Key finding: `EXT_SOURCE_1/2/3` are strongest predictors

---

## Business Rules

- Implemented in `src/rules/derivation.py`
- Contains 8 interpretable IF-THEN conditions for credit analysts
- Derived from both EDA statistical patterns and SHAP feature importance
- Acts as decision support alongside the ML model
- Validated against observed default trends in the dataset

---

## NL to SQL

| Property | Detail |
|---|---|
| **NL → SQL model** | `deepseek-r1-distill-llama-70b` via Groq API |
| **Summarization model** | `llama-3.3-70b-versatile` via Groq API |
| **SQL validation** | Rejects any query containing `DROP`, `DELETE`, `INSERT`, or `UPDATE` — SELECT only |
| **Thinking token stripping** | Removes `<think>...</think>` blocks from DeepSeek output before parsing |

**5 supported query patterns:**

1. **Aggregation** — `COUNT`, `AVG`, `SUM` over numeric columns
2. **Grouping** — `GROUP BY` categorical columns (e.g., education type, income type)
3. **Filtering** — `WHERE` clause conditions on any column
4. **Ordering** — `ORDER BY` with `ASC` / `DESC` and `LIMIT`
5. **Conditional comparisons** — range filters and multi-condition logic (`AND`, `OR`, `BETWEEN`)

**Prompt Engineering & Token Optimization**
- Uses structured prompts with schema grounding
- Enforces SELECT-only queries for safety
- Strips `<think>...</think>` tokens from DeepSeek output
- Uses concise prompts to reduce token usage and latency

---

## Known Limitations

- Only uses `application_train.csv`; bureau, installment, and credit card balance tables are not joined.
- `EXT_SOURCE_1/2/3` features are fully anonymised — their real-world meaning is unknown.
- The Streamlit UI has no authentication layer.
- The model is retrained from scratch on every `docker-compose up --build`; consider pre-training locally and mounting the `models/` volume.

---

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for Groq inference — obtain from [console.groq.com](https://console.groq.com) |

---

## .gitignore Note

`data/`, `models/`, and `.env` are excluded from version control.  
The dataset (`application_train.csv`) must be manually placed in `data/` before running the application.

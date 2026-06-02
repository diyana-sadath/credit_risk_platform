import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DB_PATH = "data/credit_risk.db"
MODEL_PATH = "models/lgbm_model.joblib"
FEATURE_LIST_PATH = "models/feature_list.json"
EVAL_METRICS_PATH = "models/eval_metrics.json"
DATA_PATH = "data/application_train.csv"
CLEAN_DATA_PATH = "data/application_train_clean.csv"
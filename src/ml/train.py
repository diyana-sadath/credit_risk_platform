"""
train.py – Train a LightGBM classifier on the cleaned Home Credit dataset.

Pipeline steps:
    1. Load cleaned CSV  (data/application_train_clean.csv)
    2. Load selected feature list  (models/feature_list.json)
    3. Split into train / test  (80/20, random_state=42)
    4. Compute scale_pos_weight to handle class imbalance
    5. Train a LightGBM classifier
    6. Evaluate on the test set  (ROC-AUC)
    7. Save the trained model  (models/lgbm_model.joblib)

Usage:
    python -m src.ml.train          (from the project root)
    python src/ml/train.py          (also works)
"""

import json
import os
import sys

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, os.pardir, os.pardir))

CLEAN_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "application_train_clean.csv")
FEATURE_LIST_PATH = os.path.join(PROJECT_ROOT, "models", "feature_list.json")
MODEL_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "models", "lgbm_model.joblib")

TARGET_COL = "TARGET"
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _load_clean_data(csv_path: str) -> pd.DataFrame:
    """Load the pre-processed CSV, raising a clear error if it is missing."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Cleaned CSV not found: {csv_path}\n"
            "Run the preprocessing pipeline first "
            "(python src/data/preprocessor.py)."
        )
    print(f"[1/5] Loading cleaned data from: {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"      Loaded {df.shape[0]:,} rows x {df.shape[1]} columns.")
    return df


def _load_feature_list(json_path: str) -> list[str]:
    """Load the ordered list of feature column names from a JSON file."""
    if not os.path.isfile(json_path):
        raise FileNotFoundError(
            f"Feature list not found: {json_path}\n"
            "Run the preprocessing pipeline first "
            "(python src/data/preprocessor.py)."
        )
    with open(json_path, "r", encoding="utf-8") as f:
        features = json.load(f)
    print(f"[2/5] Loaded {len(features)} feature names from: {json_path}")
    return features


def _split_data(
    df: pd.DataFrame,
    features: list[str],
    target: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train / test sets."""
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(
        f"[3/5] Train/test split ({1 - test_size:.0%} / {test_size:.0%}): "
        f"train={X_train.shape[0]:,}  |  test={X_test.shape[0]:,}"
    )
    return X_train, X_test, y_train, y_test


def _compute_scale_pos_weight(y: pd.Series) -> float:
    """Compute scale_pos_weight = #negative / #positive."""
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    weight = neg / pos
    print(
        f"      Class balance -- neg: {neg:,}  pos: {pos:,}  "
        f"-> scale_pos_weight = {weight:.4f}"
    )
    return weight


def _train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
) -> lgb.LGBMClassifier:
    """Train a LightGBM classifier with class-imbalance handling."""
    print("[4/5] Training LightGBM classifier ...")

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    print("      Training complete.")
    return model


def _evaluate_model(
    model: lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> float:
    """Evaluate the model using ROC-AUC on the test set."""
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"[5/5] ROC-AUC score on test set: {auc:.6f}")
    return auc


def _save_model(model: lgb.LGBMClassifier, output_path: str) -> None:
    """Persist the trained model to disk using joblib."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"      Model saved -> {output_path}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train(
    csv_path: str = CLEAN_CSV_PATH,
    feature_list_path: str = FEATURE_LIST_PATH,
    model_output_path: str = MODEL_OUTPUT_PATH,
) -> tuple[lgb.LGBMClassifier, float]:
    """Run the full training pipeline and return (model, roc_auc).

    Parameters
    ----------
    csv_path : str
        Path to the cleaned application_train_clean.csv.
    feature_list_path : str
        Path to the JSON file containing selected feature column names.
    model_output_path : str
        Destination path for the serialised model (.joblib).

    Returns
    -------
    model : lgb.LGBMClassifier
        The trained LightGBM model.
    roc_auc : float
        ROC-AUC score on the held-out test set.
    """
    # 1. Load data & features
    df = _load_clean_data(csv_path)
    features = _load_feature_list(feature_list_path)

    # 2. Validate that all expected features exist in the dataframe
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        raise KeyError(
            f"The following features from {feature_list_path} are missing in "
            f"the dataset: {missing_cols}"
        )

    # 3. Split
    X_train, X_test, y_train, y_test = _split_data(df, features)

    # 4. Class-imbalance weight
    spw = _compute_scale_pos_weight(y_train)

    # 5. Train
    model = _train_model(X_train, y_train, scale_pos_weight=spw)

    # 6. Evaluate
    roc_auc = _evaluate_model(model, X_test, y_test)

    # 7. Save
    _save_model(model, model_output_path)

    print(f"\nTraining pipeline complete.  ROC-AUC = {roc_auc:.6f}")
    return model, roc_auc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    try:
        train()
    except (FileNotFoundError, KeyError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[ERROR] An unexpected error occurred: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

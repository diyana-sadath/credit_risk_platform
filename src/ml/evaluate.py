"""
evaluate.py -- Evaluate the trained LightGBM model on the held-out test set.

Pipeline steps:
    1. Load the trained model          (models/lgbm_model.joblib)
    2. Load cleaned CSV & feature list (data/application_train_clean.csv,
                                        models/feature_list.json)
    3. Recreate the same 80/20 split   (random_state=42, stratified)
    4. Run predictions on the test set
    5. Compute & print metrics:
         - ROC-AUC
         - PR-AUC  (average_precision_score)
         - Confusion matrix
         - Classification report
    6. Save all metrics to JSON        (models/eval_metrics.json)

Usage:
    python -m src.ml.evaluate       (from the project root)
    python src/ml/evaluate.py       (also works)
"""

import json
import os
import sys

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, os.pardir, os.pardir))

CLEAN_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "application_train_clean.csv")
FEATURE_LIST_PATH = os.path.join(PROJECT_ROOT, "models", "feature_list.json")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "lgbm_model.joblib")
EVAL_METRICS_PATH = os.path.join(PROJECT_ROOT, "models", "eval_metrics.json")

TARGET_COL = "TARGET"
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _require_file(path: str, description: str) -> None:
    """Raise a clear error if a required file is missing."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{description} not found: {path}\n"
            "Run the preprocessing / training pipelines first."
        )


def _load_model(model_path: str):
    """Load the serialised LightGBM model."""
    _require_file(model_path, "Trained model")
    print(f"[1/6] Loading model from: {model_path}")
    model = joblib.load(model_path)
    print(f"      Model type: {type(model).__name__}")
    return model


def _load_clean_data(csv_path: str) -> pd.DataFrame:
    """Load the pre-processed CSV."""
    _require_file(csv_path, "Cleaned CSV")
    print(f"[2/6] Loading cleaned data from: {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"      Loaded {df.shape[0]:,} rows x {df.shape[1]} columns.")
    return df


def _load_feature_list(json_path: str) -> list[str]:
    """Load the ordered list of feature column names."""
    _require_file(json_path, "Feature list")
    with open(json_path, "r", encoding="utf-8") as f:
        features = json.load(f)
    print(f"[3/6] Loaded {len(features)} feature names from: {json_path}")
    return features


def _recreate_split(
    df: pd.DataFrame,
    features: list[str],
    target: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Recreate the exact train/test split and return (X_test, y_test)."""
    X = df[features]
    y = df[target]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(
        f"[4/6] Recreated test split: {X_test.shape[0]:,} samples "
        f"({test_size:.0%} of {df.shape[0]:,})"
    )
    return X_test, y_test


def _compute_metrics(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Run predictions, compute all evaluation metrics, and print them."""
    # Predicted probabilities and hard labels (default threshold 0.5)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # --- ROC-AUC ---
    roc_auc = roc_auc_score(y_test, y_prob)

    # --- PR-AUC (average precision) ---
    pr_auc = average_precision_score(y_test, y_prob)

    # --- Confusion matrix ---
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # --- Classification report (as dict for JSON) ---
    cls_report = classification_report(
        y_test, y_pred, target_names=["Non-Default (0)", "Default (1)"],
        output_dict=True,
    )

    # ---- Print ----
    print(f"\n[5/6] Evaluation Metrics")
    print(f"      {'='*50}")
    print(f"      ROC-AUC  : {roc_auc:.6f}")
    print(f"      PR-AUC   : {pr_auc:.6f}")
    print(f"\n      Confusion Matrix:")
    print(f"      {'':>20}  Pred 0    Pred 1")
    print(f"      {'Actual 0':>20}  {tn:>7,}   {fp:>7,}")
    print(f"      {'Actual 1':>20}  {fn:>7,}   {tp:>7,}")
    print(f"\n      Classification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["Non-Default (0)", "Default (1)"]
        )
    )

    # Build a JSON-serializable dict
    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "labels": ["Non-Default (0)", "Default (1)"],
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "classification_report": cls_report,
        "test_samples": int(len(y_test)),
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
    }
    return metrics


def _save_metrics(metrics: dict, output_path: str) -> None:
    """Persist evaluation metrics to a JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[6/6] Metrics saved -> {output_path}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate(
    model_path: str = MODEL_PATH,
    csv_path: str = CLEAN_CSV_PATH,
    feature_list_path: str = FEATURE_LIST_PATH,
    eval_metrics_path: str = EVAL_METRICS_PATH,
) -> dict:
    """Run the full evaluation pipeline and return the metrics dict.

    Parameters
    ----------
    model_path : str
        Path to the trained model (.joblib).
    csv_path : str
        Path to the cleaned application_train_clean.csv.
    feature_list_path : str
        Path to the JSON file containing selected feature column names.
    eval_metrics_path : str
        Destination for the evaluation metrics JSON.

    Returns
    -------
    metrics : dict
        Dictionary of all computed metrics.
    """
    # 1. Load model
    model = _load_model(model_path)

    # 2-3. Load data & features
    df = _load_clean_data(csv_path)
    features = _load_feature_list(feature_list_path)

    # Validate features
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        raise KeyError(
            f"Features missing from dataset: {missing_cols}"
        )

    # 4. Recreate split
    X_test, y_test = _recreate_split(df, features)

    # 5. Compute & print metrics
    metrics = _compute_metrics(model, X_test, y_test)

    # 6. Save
    _save_metrics(metrics, eval_metrics_path)

    print(f"\nEvaluation complete.  ROC-AUC = {metrics['roc_auc']:.6f}")
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    try:
        evaluate()
    except (FileNotFoundError, KeyError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[ERROR] An unexpected error occurred: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

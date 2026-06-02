"""
predict.py -- Single-applicant credit-risk prediction using the trained
LightGBM model.

Core API:
    predict_risk(applicant_dict) -> {"probability": float, "risk_band": str}

The module lazy-loads the model and feature list on first call, so
subsequent predictions reuse them without re-reading from disk.

Usage (imported):
    from src.ml.predict import predict_risk
    result = predict_risk({"EXT_SOURCE_2": 0.5, "AMT_CREDIT": 300000, ...})

Usage (standalone demo):
    python -m src.ml.predict
    python src/ml/predict.py
"""

import json
import logging
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, os.pardir, os.pardir))

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "lgbm_model.joblib")
FEATURE_LIST_PATH = os.path.join(PROJECT_ROOT, "models", "feature_list.json")

# ---------------------------------------------------------------------------
# Risk-band thresholds
# ---------------------------------------------------------------------------

_LOW_THRESHOLD = 0.24
_HIGH_THRESHOLD = 0.45

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_model = None
_features: list[str] | None = None
_explainer: shap.TreeExplainer | None = None


def _require_file(path: str, description: str) -> None:
    """Raise a clear error when a required artefact is missing."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{description} not found: {path}\n"
            "Run the training pipeline first (python src/ml/train.py)."
        )


def _get_model():
    """Return the trained model, loading it from disk on first call."""
    global _model
    if _model is None:
        _require_file(MODEL_PATH, "Trained model")
        _model = joblib.load(MODEL_PATH)
    return _model


def _get_features() -> list[str]:
    """Return the ordered feature list, loading it from disk on first call."""
    global _features
    if _features is None:
        _require_file(FEATURE_LIST_PATH, "Feature list")
        with open(FEATURE_LIST_PATH, "r", encoding="utf-8") as f:
            _features = json.load(f)
    return _features


def _get_explainer() -> shap.TreeExplainer:
    """Return the SHAP TreeExplainer, creating it once on first call.

    The explainer is bound to the current model singleton; it is
    re-created only when the model has not been loaded yet.
    """
    global _explainer
    if _explainer is None:
        _explainer = shap.TreeExplainer(_get_model())
    return _explainer


# ---------------------------------------------------------------------------
# Categorical encoding maps (mirrors sklearn LabelEncoder from preprocessor)
# ---------------------------------------------------------------------------

_CATEGORICAL_MAPS: dict[str, dict[str, int]] = {
    "FLAG_OWN_CAR": {"N": 0, "Y": 1},
    "FLAG_OWN_REALTY": {"N": 0, "Y": 1},
    "NAME_EDUCATION_TYPE": {
        "Academic degree": 0,
        "Higher education": 1,
        "Incomplete higher": 2,
        "Lower secondary": 3,
        "Secondary / secondary special": 4,
    },
    "NAME_INCOME_TYPE": {
        "Businessman": 0,
        "Commercial associate": 1,
        "Maternity leave": 2,
        "Pensioner": 3,
        "State servant": 4,
        "Student": 5,
        "Unemployed": 6,
        "Working": 7,
    },
    "NAME_CONTRACT_TYPE": {
        "Cash loans": 0,
        "Revolving loans": 1,
    },
}


def _encode_categoricals(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Convert string categorical values to their label-encoded integers.

    Uses the same mapping produced by sklearn.LabelEncoder during
    preprocessing.  Unknown values default to 0.
    """
    encoded = dict(applicant_dict)
    for col, mapping in _CATEGORICAL_MAPS.items():
        if col in encoded and isinstance(encoded[col], str):
            encoded[col] = mapping.get(encoded[col], 0)
    return encoded


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _classify_risk(probability: float) -> str:
    """Map a default probability to a human-readable risk band."""
    if probability < _LOW_THRESHOLD:
        return "Low"
    if probability > _HIGH_THRESHOLD:
        return "High"
    return "Medium"


def _build_input_frame(
    applicant_dict: dict[str, Any],
    features: list[str],
    fill_value: int | float = 0,
) -> pd.DataFrame:
    """Create a single-row DataFrame aligned to the trained feature list.

    * Keys in *applicant_dict* that match a feature column are used.
    * Missing features are filled with *fill_value* (default 0).
    * Extra keys not in the feature list are silently ignored.
    * Categorical string values are label-encoded automatically.
    """
    # Encode any categorical strings before building the frame
    applicant_dict = _encode_categoricals(applicant_dict)

    row: dict[str, Any] = {}
    for col in features:
        row[col] = applicant_dict.get(col, fill_value)

    df = pd.DataFrame([row], columns=features)
    return df


# ---------------------------------------------------------------------------
# Ratio feature derivation (mirrors preprocessor._engineer_ratios)
# ---------------------------------------------------------------------------

# (feature_name, numerator_column, denominator_column)
_RATIO_FEATURES = [
    ("CREDIT_INCOME_RATIO",  "AMT_CREDIT",    "AMT_INCOME_TOTAL"),
    ("ANNUITY_INCOME_RATIO", "AMT_ANNUITY",   "AMT_INCOME_TOTAL"),
    ("CREDIT_ANNUITY_RATIO", "AMT_CREDIT",    "AMT_ANNUITY"),
    ("EMPLOYED_BIRTH_RATIO", "DAYS_EMPLOYED",  "DAYS_BIRTH"),
]


def _compute_ratio_features(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Derive ratio features from raw applicant inputs.

    Mirrors the ratios engineered in ``preprocessor._engineer_ratios`` so
    that inference is consistent with training.  Only computes a ratio if
    it is *not* already present in the dict (allows manual override).
    """
    enriched = dict(applicant_dict)  # shallow copy
    for name, num_col, den_col in _RATIO_FEATURES:
        if name not in enriched:
            numerator = enriched.get(num_col, 0)
            denominator = enriched.get(den_col, 0)
            if denominator != 0:
                value = numerator / denominator
                if not np.isfinite(value):
                    value = 0.0
            else:
                value = 0.0
            enriched[name] = value
    return enriched


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def predict_risk(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict the credit-default probability for a single applicant.

    Parameters
    ----------
    applicant_dict : dict
        Applicant feature values keyed by column name.  Missing keys are
        filled with 0.  Extra keys are ignored.

    Returns
    -------
    dict
        {
            "probability": float,   # P(default) in [0, 1]
            "risk_band":   str,     # "Low" | "Medium" | "High"
        }
    """
    model = _get_model()
    features = _get_features()

    # Derive ratio features from raw inputs (mirrors preprocessing)
    applicant_dict = _compute_ratio_features(applicant_dict)

    X = _build_input_frame(applicant_dict, features)
    prob = float(model.predict_proba(X)[:, 1][0])

    return {
        "probability": round(prob, 6),
        "risk_band": _classify_risk(prob),
    }


def explain_prediction(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute SHAP-based explanations for a single applicant prediction.

    Uses the same preprocessing pipeline as :func:`predict_risk` to
    guarantee feature alignment.  The SHAP TreeExplainer is created
    once and reused across calls.

    Parameters
    ----------
    applicant_dict : dict
        Applicant feature values keyed by column name (same format
        accepted by :func:`predict_risk`).

    Returns
    -------
    dict
        {
            "risk_factors":       list[dict],  # top-5 positive SHAP
            "protective_factors": list[dict],  # top-5 negative SHAP
            "all_shap":           dict,         # {feature: shap_value}
        }
    """
    _EMPTY_RESULT: dict[str, Any] = {
        "risk_factors": [],
        "protective_factors": [],
        "all_shap": {},
    }

    try:
        features = _get_features()
        explainer = _get_explainer()

        # ---- Preprocessing (identical to predict_risk) ----------------
        applicant_dict = _compute_ratio_features(applicant_dict)
        input_df = _build_input_frame(applicant_dict, features)

        # ---- SHAP computation -----------------------------------------
        shap_values = explainer.shap_values(input_df)

        # For binary classifiers shap_values is a list of two arrays;
        # use the positive-class (index 1) contributions.
        if isinstance(shap_values, list):
            sv = np.array(shap_values[1]).flatten()
        else:
            sv = np.array(shap_values).flatten()

        # ---- Build (feature, shap_value) pairs sorted by |value| -----
        feature_shap_pairs = sorted(
            zip(features, sv.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        # ---- Categorise into risk / protective factors ----------------
        risk_factors: list[dict[str, Any]] = []
        protective_factors: list[dict[str, Any]] = []

        for feat, val in feature_shap_pairs:
            entry = {
                "feature": feat,
                "impact": round(abs(val), 6),
                "direction": "up" if val > 0 else "down",
            }
            if val > 0 and len(risk_factors) < 5:
                risk_factors.append(entry)
            elif val < 0 and len(protective_factors) < 5:
                protective_factors.append(entry)

        # ---- All SHAP values as flat dict -----------------------------
        all_shap = {feat: round(float(val), 6) for feat, val in feature_shap_pairs}

        return {
            "risk_factors": risk_factors,
            "protective_factors": protective_factors,
            "all_shap": all_shap,
        }

    except Exception:
        logging.getLogger(__name__).exception(
            "SHAP explanation failed; returning empty result."
        )
        return _EMPTY_RESULT


def get_prediction_explanation(
    applicant_dict: dict[str, Any], top_n: int = 7
) -> list[dict[str, Any]]:
    """Return top feature contributions for a single prediction.

    Tries LightGBM's built-in SHAP values (``pred_contrib``) for a
    per-instance explanation first, then falls back to global feature
    importance if that is unavailable.

    Returns
    -------
    list[dict]
        Sorted by absolute contribution, each dict has keys:
        ``feature``, ``contribution``, ``value``.
    """
    model = _get_model()
    features = _get_features()

    # Remember which features the user actually provided (before enrichment)
    allowed_features = set(applicant_dict.keys())

    applicant_dict = _compute_ratio_features(applicant_dict)
    X = _build_input_frame(applicant_dict, features)

    try:
        # LightGBM booster returns SHAP-like values in log-odds space
        raw = model.booster_.predict(X.values, pred_contrib=True)
        contribs = raw[0, :-1]  # drop bias term (last column)
    except Exception:
        # Fallback: global feature importance (split-based)
        contribs = model.feature_importances_.astype(float)

    results = [
        {
            "feature": features[i],
            "contribution": float(contribs[i]),
            "value": float(X.iloc[0, i]),
        }
        for i in range(len(features))
    ]

    # Only keep features the user actually provided
    results = [e for e in results if e["feature"] in allowed_features]

    results.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return results[:top_n]


# ---------------------------------------------------------------------------
# Standalone demo
# ---------------------------------------------------------------------------


def _demo() -> None:
    """Run a quick sanity-check prediction with dummy data."""
    features = _get_features()

    # Build a minimal sample -- all zeros (should be low risk)
    sample_empty: dict[str, Any] = {}
    result_empty = predict_risk(sample_empty)

    print("=== Credit Risk Prediction Demo ===\n")
    print(f"Feature count : {len(features)}")
    print(f"\n--- Prediction (all features defaulted to 0) ---")
    print(f"  Probability : {result_empty['probability']}")
    print(f"  Risk band   : {result_empty['risk_band']}")

    # Build a second sample with a few realistic values
    sample_partial = {
        "EXT_SOURCE_2": 0.25,
        "EXT_SOURCE_3": 0.15,
        "AMT_CREDIT": 500000,
        "AMT_INCOME_TOTAL": 120000,
        "DAYS_BIRTH": -15000,
        "DAYS_EMPLOYED": -1500,
    }
    result_partial = predict_risk(sample_partial)

    supplied = [k for k in sample_partial if k in features]
    missing = len(features) - len(supplied)

    print(f"\n--- Prediction (partial input: {len(supplied)} supplied, "
          f"{missing} defaulted) ---")
    print(f"  Probability : {result_partial['probability']}")
    print(f"  Risk band   : {result_partial['risk_band']}")

    print("\nDemo complete.")


def main() -> None:
    try:
        _demo()
    except (FileNotFoundError, KeyError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[ERROR] An unexpected error occurred: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
Function 18: explain_with_shap
Function 19: generate_ml_explanation

Local explainability for Isolation Forest anomaly detection using SHAP TreeExplainer
and evidence-based, CA-readable narrative generation.
"""
from typing import Any, Dict, List, Optional, Union
import re
import numpy as np
import pandas as pd
import shap

from backend.app.detectors.isolation_forest import IsolationForestWrapper


# TreeExplainer construction is expensive. Reuse one explainer per fitted
# model during an analysis run while keeping the public function contract
# unchanged for callers and tests.
_TREE_EXPLAINER_CACHE: dict[int, Any] = {}


def explain_with_shap(
    model: Union[IsolationForestWrapper, Any],
    features_df: pd.DataFrame,
    transaction_id: str,
) -> Dict[str, Any]:
    """
    Generate a local SHAP explanation for a specific transaction scored by Isolation Forest.

    Computes feature contributions indicating which attributes pushed the transaction
    toward being flagged as an anomaly (shorter tree path length).

    Guarantees:
    - Deterministic output.
    - Feature alignment: feature names, feature values, and SHAP contributions remain 1:1 aligned.
    - Features ranked in descending order of anomaly contribution.
    - Non-accusatory: purely statistical explanation.

    Parameters
    ----------
    model : IsolationForestWrapper or IsolationForest
        Trained Isolation Forest model wrapper or estimator.
    features_df : pd.DataFrame
        DataFrame containing 'transaction_id' and the model's feature columns.
    transaction_id : str
        The unique transaction identifier to explain.

    Returns
    -------
    Dict[str, Any]
        Structured dictionary containing:
        - 'transaction_id': str
        - 'base_value': float
        - 'features': list of dicts with 'feature_name', 'feature_value',
          'shap_value', 'anomaly_contribution', 'abs_importance'.

    Raises
    ------
    TypeError
        If model or features_df is not of expected type.
    ValueError
        If features_df is empty or missing required columns.
    KeyError
        If transaction_id is not found in features_df.
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.utils.validation import check_is_fitted
    from backend.app.processing.feature_engineering import MODEL_FEATURE_COLUMNS

    if not isinstance(model, (IsolationForestWrapper, IsolationForest)):
        raise TypeError(f"Expected IsolationForestWrapper or IsolationForest, got {type(model).__name__}")

    underlying_model = getattr(model, "model", model)
    try:
        check_is_fitted(underlying_model)
    except Exception as exc:
        raise ValueError(f"Model is not fitted: {exc}") from exc

    if not isinstance(features_df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(features_df).__name__}")

    if features_df.empty:
        raise ValueError("Cannot explain transaction on an empty DataFrame.")

    if "transaction_id" not in features_df.columns:
        raise ValueError("features_df must contain 'transaction_id' column.")

    feature_names = getattr(model, "feature_names", MODEL_FEATURE_COLUMNS)
    missing_cols = [c for c in feature_names if c not in features_df.columns]
    if missing_cols:
        raise ValueError(f"features_df is missing model features: {missing_cols}")

    for col in feature_names:
        if not pd.api.types.is_numeric_dtype(features_df[col]):
            raise ValueError(f"Model feature column '{col}' must be numeric, got dtype {features_df[col].dtype}")

    tx_match = features_df[features_df["transaction_id"] == str(transaction_id)]
    if tx_match.empty:
        raise KeyError(f"Transaction ID '{transaction_id}' not found in features_df.")
    if len(tx_match) > 1:
        raise ValueError(f"Transaction ID '{transaction_id}' matched multiple rows; unique transaction required.")

    # Extract exact feature vector in model's canonical order
    tx_row = tx_match.iloc[0]
    x_vec = tx_match[feature_names].to_numpy(dtype=np.float64)
    if not np.isfinite(x_vec).all():
        raise ValueError(f"Transaction '{transaction_id}' contains non-finite feature values (NaN, inf, or -inf).")

    # Initialize SHAP TreeExplainer for scikit-learn IsolationForest once per
    # fitted model. Rebuilding it for every transaction made larger uploads
    # appear to fail while the request was still doing valid work.
    model_cache_key = id(underlying_model)
    explainer = _TREE_EXPLAINER_CACHE.get(model_cache_key)
    if explainer is None:
        explainer = shap.TreeExplainer(underlying_model)
        _TREE_EXPLAINER_CACHE[model_cache_key] = explainer
    raw_shap = explainer.shap_values(x_vec)

    # Scikit-learn IsolationForest TreeExplainer outputs path length deviations
    if isinstance(raw_shap, list):
        sv = np.asarray(raw_shap[0]).flatten()
    else:
        sv = np.asarray(raw_shap).flatten()

    expected_val = explainer.expected_value
    if isinstance(expected_val, (list, np.ndarray)):
        base_value = float(expected_val[0])
    else:
        base_value = float(expected_val)

    # In Isolation Forest: smaller path length = anomaly.
    # A negative raw SHAP value pulls path length down below average -> pushes toward anomaly.
    # Therefore anomaly_contribution = -shap_value
    features_list: List[Dict[str, Any]] = []
    for i, fname in enumerate(feature_names):
        fval = float(tx_row[fname])
        sval = float(sv[i])
        anom_contrib = -sval
        features_list.append({
            "feature_name": fname,
            "feature_value": round(fval, 4),
            "shap_value": round(sval, 4),
            "anomaly_contribution": round(anom_contrib, 4),
            "abs_importance": round(abs(sval), 4),
        })

    # Sort descending by anomaly_contribution (most anomalous features first)
    features_list.sort(key=lambda item: item["anomaly_contribution"], reverse=True)

    return {
        "transaction_id": str(transaction_id),
        "base_value": round(base_value, 4),
        "model_output": round(float(base_value + np.sum(sv)), 4),
        "features": features_list,
        "top_features": [item["feature_name"] for item in features_list[:3]],
    }


# CA-friendly descriptive mappings for financial features
_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "amount": "transaction amount is unusually large",
    "log_amount": "log-scaled transaction magnitude deviates from baseline",
    "amount_to_vendor_mean_ratio": "amount is substantially higher than the counterparty's historical average",
    "amount_to_vendor_median_ratio": "amount significantly exceeds the counterparty's median billing level",
    "vendor_amount_zscore": "amount is multiple standard deviations outside normal vendor billing variance",
    "pair_transaction_count": "transaction occurs within a rare or infrequent account-counterparty pairing",
    "vendor_transaction_count": "counterparty has very few historical transactions",
    "has_vendor_baseline": "counterparty has no established prior transaction baseline",
    "is_month_end": "transaction was posted on a calendar month-end",
    "is_debit": "unusual debit/credit classification for this ledger category",
    "entry_dayofweek": "transaction occurred on an atypical day of the week",
    "entry_day": "calendar day timing deviates from regular scheduling",
    "entry_month": "fiscal period timing is atypical",
    "vendor_std_amount": "counterparty historically exhibits high volatility in billed amounts",
    "vendor_mean_amount": "counterparty baseline average is unusually distant from this entry",
    "vendor_median_amount": "counterparty baseline median is unusually distant from this entry",
}


def generate_ml_explanation(
    shap_values: Dict[str, Any],
    transaction: Optional[Union[Dict[str, Any], pd.Series]] = None,
) -> str:
    """
    Translate structured SHAP feature contributions into a concise, CA-readable narrative.

    Guarantees:
    - Audience: Tailored for Chartered Accountants and internal audit teams.
    - Non-accusatory: Purely evidence-based observations. NEVER claims 'fraud'.
    - Gracefully handles missing metadata, empty features, or negative contributions.

    Parameters
    ----------
    shap_values : Dict[str, Any]
        Output dictionary from explain_with_shap containing 'features' and 'transaction_id'.
    transaction : dict or pd.Series, optional
        Additional contextual metadata for the transaction (e.g. amount, counterparty_name).

    Returns
    -------
    str
        Plain-English audit explanation.
    """
    if shap_values is None or (isinstance(shap_values, dict) and not shap_values):
        return "Transaction shows normal profile with no significant ML anomaly indicators."
    if not isinstance(shap_values, dict):
        raise TypeError(f"Expected shap_values to be a dict, got {type(shap_values).__name__}")

    tx_id = shap_values.get("transaction_id", "Unknown")
    features = shap_values.get("features", [])

    # Filter features that positively contributed to anomaly (anomaly_contribution > 0)
    anomaly_drivers = [f for f in features if f.get("anomaly_contribution", 0.0) > 0.0]

    # Contextual fields if available
    tx_meta = transaction.to_dict() if isinstance(transaction, pd.Series) else (transaction or {})
    def _clean_text(value: Any) -> Optional[str]:
        if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned and cleaned.lower() != "nan" else None

    counterparty = _clean_text(tx_meta.get("counterparty_name"))
    account = _clean_text(tx_meta.get("account_head"))
    amount = tx_meta.get("amount")

    # Construct context prefix
    prefix_parts = [f"Transaction {tx_id}"]
    if amount is not None and not (isinstance(amount, float) and np.isnan(amount)):
        try:
            prefix_parts.append(f"for {float(amount):,.2f}")
        except (ValueError, TypeError):
            pass
    if counterparty:
        prefix_parts.append(f"with '{counterparty}'")
    if account:
        prefix_parts.append(f"under account '{account}'")

    subject_str = " ".join(prefix_parts)

    if not anomaly_drivers:
        return f"{subject_str} conforms to standard behavioral baselines with no significant statistical anomalies detected."

    # Take top 2-3 anomaly drivers
    top_drivers = anomaly_drivers[:3]
    reasons = []
    for driver in top_drivers:
        fname = driver.get("feature_name", "")
        fval = driver.get("feature_value")
        desc = _FEATURE_DESCRIPTIONS.get(fname, f"unusual pattern in '{fname}'")
        if fname == "amount_to_vendor_mean_ratio" and isinstance(fval, (int, float)) and fval > 1.0:
            desc = f"{desc} ({fval:.1f}× counterparty average)"
        elif fname == "pair_transaction_count" and isinstance(fval, (int, float)):
            desc = f"{desc} (occurred {int(fval)} time{'s' if int(fval) != 1 else ''} in analyzed data)"
        elif fname == "vendor_amount_zscore" and isinstance(fval, (int, float)) and abs(fval) > 2.0:
            desc = f"{desc} ({fval:+.1f} standard deviations)"
        reasons.append(desc)

    reasons_str = "; and ".join(reasons)
    explanation = (
        f"{subject_str} was flagged by the unsupervised anomaly model because {reasons_str}. "
        "Verification against supporting invoice, approval trail, and documentation is recommended."
    )

    # Final guardrail: ensure no accusatory language
    forbidden_terms = [
        "fraudulent", "fraud", "criminal", "crime", "guilty", "theft",
        "illegal", "scam", "stolen", "corrupt",
    ]
    forbidden_pattern = re.compile(
        r"\b(?:" + "|".join(map(re.escape, forbidden_terms)) + r")\b",
        re.IGNORECASE,
    )
    explanation = forbidden_pattern.sub("unusual pattern", explanation)

    return explanation

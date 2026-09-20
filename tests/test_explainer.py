"""Unit and integration tests for SHAP Explainability & ML Explanations (Functions 18 & 19).
"""

import numpy as np
import pandas as pd
import pytest

from backend.app.detectors.isolation_forest import train_isolation_forest
from backend.app.processing.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    engineer_features,
)
from backend.app.scoring.explainer import (
    explain_with_shap,
    generate_ml_explanation,
)


@pytest.fixture
def trained_model_and_features():
    """Builds a dataset with a known outlier and trains an Isolation Forest model."""
    cleaned_df = pd.DataFrame({
        "transaction_id": [f"TX_{i:02d}" for i in range(25)],
        "entry_date": ["2025-03-31" if i == 24 else "2025-03-15" for i in range(25)],
        "account_head": ["Special Services" if i == 24 else "Office Supplies" for i in range(25)],
        "counterparty_name": ["New Vendor" if i == 24 else "Stationery Mart" for i in range(25)],
        "amount": [150.0] * 24 + [75000.0],
        "debit_credit": ["Dr"] * 25,
    })

    features_df = engineer_features(cleaned_df)
    model = train_isolation_forest(features_df, contamination=0.05, random_state=42)
    return model, features_df, cleaned_df


def test_explain_with_shap_success(trained_model_and_features):
    model, features_df, _ = trained_model_and_features
    res = explain_with_shap(model, features_df, "TX_24")

    assert res["transaction_id"] == "TX_24"
    assert "base_value" in res
    assert "features" in res
    assert len(res["features"]) == len(MODEL_FEATURE_COLUMNS)

    # First feature must have highest anomaly contribution
    contributions = [f["anomaly_contribution"] for f in res["features"]]
    assert contributions == sorted(contributions, reverse=True)


def test_explain_with_shap_outlier_top_contributors(trained_model_and_features):
    model, features_df, _ = trained_model_and_features
    res = explain_with_shap(model, features_df, "TX_24")

    top_feature_names = [f["feature_name"] for f in res["features"][:3]]
    # Top features for TX_24 must relate to amount, ratios, or pairing
    assert any(col in top_feature_names for col in [
        "amount", "log_amount", "amount_to_vendor_mean_ratio",
        "amount_to_vendor_median_ratio", "has_vendor_baseline", "pair_transaction_count"
    ])


def test_explain_with_shap_unknown_id_raises(trained_model_and_features):
    model, features_df, _ = trained_model_and_features
    with pytest.raises(KeyError, match="Transaction ID 'NON_EXISTENT' not found"):
        explain_with_shap(model, features_df, "NON_EXISTENT")


def test_explain_with_shap_invalid_types(trained_model_and_features):
    model, features_df, _ = trained_model_and_features
    with pytest.raises(TypeError):
        explain_with_shap(model, [1, 2, 3], "TX_01")


def test_generate_ml_explanation_with_shap(trained_model_and_features):
    model, features_df, cleaned_df = trained_model_and_features
    shap_res = explain_with_shap(model, features_df, "TX_24")
    tx_meta = cleaned_df[cleaned_df["transaction_id"] == "TX_24"].iloc[0].to_dict()

    explanation = generate_ml_explanation(shap_res, tx_meta)
    assert isinstance(explanation, str)
    assert "Transaction TX_24" in explanation
    assert len(explanation) > 20


def test_generate_ml_explanation_no_fraud_vocabulary(trained_model_and_features):
    model, features_df, cleaned_df = trained_model_and_features
    shap_res = explain_with_shap(model, features_df, "TX_24")
    tx_meta = cleaned_df[cleaned_df["transaction_id"] == "TX_24"].iloc[0].to_dict()

    explanation = generate_ml_explanation(shap_res, tx_meta).lower()

    forbidden_words = ["fraud", "fraudulent", "crime", "illegal", "guilty", "scam"]
    for word in forbidden_words:
        assert word not in explanation, f"Forbidden word '{word}' found in explanation!"


def test_generate_ml_explanation_empty_or_none():
    fallback = generate_ml_explanation(None)
    assert isinstance(fallback, str)
    assert len(fallback) > 10

    fallback2 = generate_ml_explanation({})
    assert isinstance(fallback2, str)


def test_integration_full_ml_explainability_pipeline(trained_model_and_features):
    model, features_df, cleaned_df = trained_model_and_features

    # Explain every transaction and verify all are well-formed strings
    for tx_id in features_df["transaction_id"][:5]:
        shap_res = explain_with_shap(model, features_df, tx_id)
        tx_row = cleaned_df[cleaned_df["transaction_id"] == tx_id].iloc[0]
        text = generate_ml_explanation(shap_res, tx_row)

        assert isinstance(text, str)
        assert tx_id in text or "Transaction" in text

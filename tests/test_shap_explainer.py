"""
Unit tests for Function 18 (explain_with_shap) and Function 19 (generate_ml_explanation).
"""
import numpy as np
import pandas as pd
import pytest

from backend.app.detectors.isolation_forest import (
    train_isolation_forest,
    score_transactions,
)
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
    """Build a trained model and feature matrix with a distinct anomaly."""
    cleaned_df = pd.DataFrame({
        "transaction_id": [f"TX_{i:03d}" for i in range(30)],
        "entry_date": ["2025-04-15"] * 30,
        "account_head": ["Office Supplies"] * 30,
        "counterparty_name": ["Vendor Alpha"] * 29 + ["Vendor Omega"],
        "amount": [500.0] * 29 + [150000.0],
        "debit_credit": ["Dr"] * 30,
    })

    features_df = engineer_features(cleaned_df)
    model = train_isolation_forest(features_df, contamination=0.05, random_state=42)
    return model, features_df, cleaned_df


# ---------------------------------------------------------------------------
# Function 18: explain_with_shap tests
# ---------------------------------------------------------------------------

def test_explain_with_shap_structure_and_types(trained_model_and_features):
    """Test 1: Output structure has transaction_id, base_value, and aligned feature list."""
    model, features_df, _ = trained_model_and_features
    res = explain_with_shap(model, features_df, "TX_029")

    assert isinstance(res, dict)
    assert res["transaction_id"] == "TX_029"
    assert "base_value" in res
    assert isinstance(res["features"], list)
    assert len(res["features"]) == len(MODEL_FEATURE_COLUMNS)

    # Check each feature entry
    for item in res["features"]:
        assert "feature_name" in item
        assert "feature_value" in item
        assert "shap_value" in item
        assert "anomaly_contribution" in item
        assert "abs_importance" in item


def test_explain_with_shap_ranking_descending(trained_model_and_features):
    """Test 2: Features are ranked in descending order of anomaly contribution."""
    model, features_df, _ = trained_model_and_features
    res = explain_with_shap(model, features_df, "TX_029")

    contributions = [f["anomaly_contribution"] for f in res["features"]]
    assert contributions == sorted(contributions, reverse=True)


def test_explain_with_shap_alignment(trained_model_and_features):
    """Test 3: Feature values in explanation match original feature matrix exactly."""
    model, features_df, _ = trained_model_and_features
    res = explain_with_shap(model, features_df, "TX_029")

    tx_row = features_df[features_df["transaction_id"] == "TX_029"].iloc[0]
    for item in res["features"]:
        expected_val = float(tx_row[item["feature_name"]])
        assert pytest.approx(expected_val, abs=1e-3) == item["feature_value"]


def test_explain_with_shap_outlier_top_feature(trained_model_and_features):
    """Test 4: The 150,000 transaction has amount/vendor ratio among top anomaly drivers."""
    model, features_df, _ = trained_model_and_features
    res = explain_with_shap(model, features_df, "TX_029")

    top_feature_names = [f["feature_name"] for f in res["features"][:3]]
    # Amount, log_amount, or vendor ratios should be among the top anomaly contributors
    assert any("amount" in fname for fname in top_feature_names)


def test_explain_with_shap_missing_id_raises(trained_model_and_features):
    """Test 5: Non-existent transaction ID raises KeyError."""
    model, features_df, _ = trained_model_and_features
    with pytest.raises(KeyError, match="not found in features_df"):
        explain_with_shap(model, features_df, "NON_EXISTENT_TX_ID")


def test_explain_with_shap_empty_dataframe_raises(trained_model_and_features):
    """Test 6: Empty DataFrame raises ValueError."""
    model, features_df, _ = trained_model_and_features
    empty_df = pd.DataFrame(columns=features_df.columns)
    with pytest.raises(ValueError, match="empty DataFrame"):
        explain_with_shap(model, empty_df, "TX_001")


def test_explain_with_shap_invalid_types_raises(trained_model_and_features):
    """Test 7: Invalid argument types raise TypeError."""
    model, features_df, _ = trained_model_and_features
    with pytest.raises(TypeError, match="Expected IsolationForestWrapper"):
        explain_with_shap("invalid_model", features_df, "TX_001")  # type: ignore

    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        explain_with_shap(model, "invalid_df", "TX_001")  # type: ignore


# ---------------------------------------------------------------------------
# Function 19: generate_ml_explanation tests
# ---------------------------------------------------------------------------

def test_generate_ml_explanation_with_metadata(trained_model_and_features):
    """Test 8: Generates rich, evidence-based narrative using transaction metadata."""
    model, features_df, cleaned_df = trained_model_and_features
    shap_res = explain_with_shap(model, features_df, "TX_029")
    tx_meta = cleaned_df[cleaned_df["transaction_id"] == "TX_029"].iloc[0]

    narrative = generate_ml_explanation(shap_res, tx_meta)

    assert isinstance(narrative, str)
    assert "TX_029" in narrative
    assert "Vendor Omega" in narrative
    assert "flagged" in narrative.lower() or "unusual" in narrative.lower()


def test_generate_ml_explanation_missing_metadata(trained_model_and_features):
    """Test 9: Generates valid narrative even if transaction metadata is omitted."""
    model, features_df, _ = trained_model_and_features
    shap_res = explain_with_shap(model, features_df, "TX_029")

    narrative = generate_ml_explanation(shap_res, transaction=None)

    assert isinstance(narrative, str)
    assert "TX_029" in narrative
    assert len(narrative) > 20


def test_generate_ml_explanation_normal_transaction(trained_model_and_features):
    """Test 10: Normal transaction reports standard baseline behavior."""
    model, features_df, cleaned_df = trained_model_and_features
    shap_res = explain_with_shap(model, features_df, "TX_001")
    tx_meta = cleaned_df[cleaned_df["transaction_id"] == "TX_001"].iloc[0]

    narrative = generate_ml_explanation(shap_res, tx_meta)
    assert isinstance(narrative, str)
    assert "TX_001" in narrative


def test_generate_ml_explanation_guardrails_no_fraud():
    """Test 11: Guardrails prevent accusatory terms like 'fraud' or 'fraudulent'."""
    shap_values = {
        "transaction_id": "TX_TEST",
        "features": [
            {"feature_name": "amount", "anomaly_contribution": 2.5},
            {"feature_name": "pair_transaction_count", "anomaly_contribution": 1.2},
        ],
    }
    tx_meta = {"counterparty_name": "Suspicious Counterparty", "amount": 100000.0}

    narrative = generate_ml_explanation(shap_values, tx_meta)

    assert "fraud" not in narrative.lower()
    assert "criminal" not in narrative.lower()
    assert "guilty" not in narrative.lower()


def test_generate_ml_explanation_invalid_type():
    """Test 12: Non-dict shap_values raises TypeError."""
    with pytest.raises(TypeError, match="Expected shap_values to be a dict"):
        generate_ml_explanation("not_a_dict")  # type: ignore

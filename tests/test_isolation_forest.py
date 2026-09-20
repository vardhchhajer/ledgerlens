"""Comprehensive unit and integration tests for Isolation Forest Detector (Functions 16 & 17).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from backend.app.detectors.isolation_forest import (
    IsolationForestWrapper,
    score_transactions,
    train_isolation_forest,
)
from backend.app.processing.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    engineer_features,
)


@pytest.fixture
def synthetic_features_df():
    """Generates synthetic feature matrix with normal and outlier transactions."""
    n_samples = 50
    rng = np.random.default_rng(42)

    data = {
        "transaction_id": [f"TX{i:03d}" for i in range(n_samples)],
        "amount": rng.normal(1000.0, 100.0, n_samples),
        "log_amount": np.log1p(rng.normal(1000.0, 100.0, n_samples)),
        "is_debit": rng.choice([0, 1], n_samples),
        "entry_year": np.full(n_samples, 2025),
        "entry_month": rng.integers(1, 13, n_samples),
        "entry_day": rng.integers(1, 29, n_samples),
        "entry_dayofweek": rng.integers(0, 7, n_samples),
        "is_month_end": rng.choice([0, 1], n_samples),
        "has_vendor_baseline": np.ones(n_samples),
        "vendor_transaction_count": rng.integers(5, 50, n_samples),
        "vendor_mean_amount": np.full(n_samples, 1000.0),
        "vendor_median_amount": np.full(n_samples, 1000.0),
        "vendor_std_amount": np.full(n_samples, 100.0),
        "amount_to_vendor_mean_ratio": np.full(n_samples, 1.0),
        "amount_to_vendor_median_ratio": np.full(n_samples, 1.0),
        "vendor_amount_zscore": np.zeros(n_samples),
        "pair_transaction_count": rng.integers(3, 30, n_samples),
    }

    # Inject an extreme anomaly at index 49
    data["amount"][49] = 1_000_000.0
    data["log_amount"][49] = np.log1p(1_000_000.0)
    data["amount_to_vendor_mean_ratio"][49] = 1000.0
    data["amount_to_vendor_median_ratio"][49] = 1000.0
    data["vendor_amount_zscore"][49] = 999.0

    return pd.DataFrame(data)


def test_train_isolation_forest_normal(synthetic_features_df):
    model_wrapper = train_isolation_forest(synthetic_features_df, contamination=0.05, random_state=42)
    assert isinstance(model_wrapper, IsolationForestWrapper)
    assert isinstance(model_wrapper.model, IsolationForest)
    assert model_wrapper.feature_names == MODEL_FEATURE_COLUMNS
    assert model_wrapper.random_state == 42


def test_train_isolation_forest_excludes_transaction_id(synthetic_features_df):
    model_wrapper = train_isolation_forest(synthetic_features_df)
    assert "transaction_id" not in model_wrapper.feature_names
    assert model_wrapper.model.n_features_in_ == len(MODEL_FEATURE_COLUMNS)


def test_train_isolation_forest_reproducibility(synthetic_features_df):
    m1 = train_isolation_forest(synthetic_features_df, random_state=42)
    m2 = train_isolation_forest(synthetic_features_df, random_state=42)

    X = synthetic_features_df[MODEL_FEATURE_COLUMNS].values
    assert np.allclose(m1.score_samples(X), m2.score_samples(X))


def test_train_isolation_forest_small_dataset():
    small_data = {
        "transaction_id": ["T1", "T2"],
        **{col: [1.0, 2.0] for col in MODEL_FEATURE_COLUMNS}
    }
    df = pd.DataFrame(small_data)
    model_wrapper = train_isolation_forest(df)
    assert model_wrapper is not None


def test_train_isolation_forest_constant_features():
    const_data = {
        "transaction_id": [f"T{i}" for i in range(10)],
        **{col: [5.0] * 10 for col in MODEL_FEATURE_COLUMNS}
    }
    df = pd.DataFrame(const_data)
    model_wrapper = train_isolation_forest(df)
    assert model_wrapper is not None


def test_train_isolation_forest_empty_raises():
    empty_df = pd.DataFrame(columns=["transaction_id"] + MODEL_FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="Cannot train IsolationForest on an empty DataFrame"):
        train_isolation_forest(empty_df)


def test_train_isolation_forest_missing_columns_raises():
    df = pd.DataFrame({"transaction_id": ["T1"], "amount": [100.0]})
    with pytest.raises(ValueError, match="missing required model feature columns"):
        train_isolation_forest(df)


def test_train_isolation_forest_invalid_type_raises():
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        train_isolation_forest([1, 2, 3])


def test_score_transactions_schema_and_types(synthetic_features_df):
    model = train_isolation_forest(synthetic_features_df)
    res = score_transactions(model, synthetic_features_df)

    expected_cols = ["transaction_id", "detector_name", "is_flagged", "score", "reason", "metadata"]
    assert list(res.columns) == expected_cols
    assert len(res) == len(synthetic_features_df)
    assert res["detector_name"].iloc[0] == "isolation_forest"
    assert res["is_flagged"].dtype == bool
    assert res["score"].dtype == np.float64


def test_score_transactions_range_and_direction(synthetic_features_df):
    model = train_isolation_forest(synthetic_features_df)
    res = score_transactions(model, synthetic_features_df)

    # Scores must be strictly in [0.0, 1.0]
    assert (res["score"] >= 0.0).all()
    assert (res["score"] <= 1.0).all()

    # Outlier at index 49 (TX049) must have high score and be flagged
    outlier_res = res[res["transaction_id"] == "TX049"].iloc[0]
    normal_res = res[res["transaction_id"] == "TX000"].iloc[0]

    assert outlier_res["score"] > normal_res["score"]
    assert outlier_res["is_flagged"] == True


def test_score_transactions_preserves_transaction_ids(synthetic_features_df):
    model = train_isolation_forest(synthetic_features_df)
    res = score_transactions(model, synthetic_features_df)

    assert list(res["transaction_id"]) == list(synthetic_features_df["transaction_id"])


def test_score_transactions_empty_dataframe(synthetic_features_df):
    model = train_isolation_forest(synthetic_features_df)
    empty_df = pd.DataFrame(columns=synthetic_features_df.columns)
    res = score_transactions(model, empty_df)

    assert len(res) == 0
    assert "score" in res.columns


def test_score_transactions_missing_transaction_id_raises(synthetic_features_df):
    model = train_isolation_forest(synthetic_features_df)
    no_tx = synthetic_features_df.drop(columns=["transaction_id"])
    with pytest.raises(ValueError, match="must contain 'transaction_id'"):
        score_transactions(model, no_tx)


def test_score_transactions_missing_feature_columns_raises(synthetic_features_df):
    model = train_isolation_forest(synthetic_features_df)
    bad_df = synthetic_features_df.drop(columns=["amount"])
    with pytest.raises(ValueError, match="missing feature columns"):
        score_transactions(model, bad_df)


def test_integration_engineer_features_to_scoring():
    """Full integration test: raw cleaned df -> engineer_features -> train -> score."""
    cleaned_df = pd.DataFrame({
        "transaction_id": [f"TX_{i}" for i in range(20)],
        "entry_date": ["2025-03-15"] * 20,
        "account_head": ["Office Supplies"] * 20,
        "counterparty_name": ["Vendor Alpha"] * 20,
        "amount": [100.0] * 19 + [50000.0],
        "debit_credit": ["Dr"] * 20,
    })

    features_df = engineer_features(cleaned_df)
    assert len(features_df) == 20

    model = train_isolation_forest(features_df, contamination=0.05, random_state=42)
    scores_df = score_transactions(model, features_df)

    assert len(scores_df) == 20
    # The 50,000 transaction must be flagged
    outlier = scores_df.iloc[-1]
    assert outlier["transaction_id"] == "TX_19"
    assert bool(outlier["is_flagged"]) is True
    assert outlier["score"] > 0.8

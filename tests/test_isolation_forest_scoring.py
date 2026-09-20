"""
Dedicated Unit & Integration Tests for Function 17: score_transactions(model, features_df)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from backend.app.detectors.isolation_forest import (
    IsolationForestWrapper,
    score_transactions,
    train_isolation_forest,
)
from backend.app.ingestion.loaders import (
    load_csv,
    load_excel,
    map_columns_to_schema,
    parse_tally_xml,
    standardize_dates,
    standardize_amounts,
    normalize_account_names,
    handle_missing_values,
    remove_exact_duplicates,
)
from backend.app.processing.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    engineer_features,
)

EXPECTED_OUTPUT_COLUMNS = [
    "transaction_id",
    "detector_name",
    "is_flagged",
    "score",
    "reason",
    "metadata",
]


@pytest.fixture
def sample_feature_matrix():
    """Generates a reproducible 25-row engineered feature matrix with 1 severe outlier."""
    rng = np.random.default_rng(42)
    n = 25
    data = {
        "transaction_id": [f"TX{i:03d}" for i in range(n)],
        "amount": rng.normal(1000.0, 50.0, n),
        "log_amount": np.log1p(rng.normal(1000.0, 50.0, n)),
        "is_debit": rng.choice([0, 1], n),
        "entry_year": np.full(n, 2025),
        "entry_month": rng.integers(1, 13, n),
        "entry_day": rng.integers(1, 29, n),
        "entry_dayofweek": rng.integers(0, 7, n),
        "is_month_end": rng.choice([0, 1], n),
        "has_vendor_baseline": np.ones(n),
        "vendor_transaction_count": rng.integers(5, 50, n),
        "vendor_mean_amount": np.full(n, 1000.0),
        "vendor_median_amount": np.full(n, 1000.0),
        "vendor_std_amount": np.full(n, 50.0),
        "amount_to_vendor_mean_ratio": np.full(n, 1.0),
        "amount_to_vendor_median_ratio": np.full(n, 1.0),
        "vendor_amount_zscore": np.zeros(n),
        "pair_transaction_count": rng.integers(3, 30, n),
    }
    # Outlier at index 24
    data["amount"][24] = 750000.0
    data["log_amount"][24] = np.log1p(750000.0)
    data["amount_to_vendor_mean_ratio"][24] = 750.0
    data["amount_to_vendor_median_ratio"][24] = 750.0
    data["vendor_amount_zscore"][24] = 14980.0

    return pd.DataFrame(data)


@pytest.fixture
def fitted_model(sample_feature_matrix):
    return train_isolation_forest(sample_feature_matrix, contamination=0.05, random_state=42)


def test_score_transactions_basic(fitted_model, sample_feature_matrix):
    """Test 1: Valid fitted model + feature DataFrame returns one score per transaction."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    assert isinstance(res, pd.DataFrame)
    assert len(res) == len(sample_feature_matrix)


def test_score_transactions_output_columns(fitted_model, sample_feature_matrix):
    """Test 2: Verify exact canonical schema."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    assert list(res.columns) == EXPECTED_OUTPUT_COLUMNS


def test_score_transactions_row_count(fitted_model, sample_feature_matrix):
    """Test 3: Output row count matches input row count exactly."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    assert len(res) == 25


def test_score_transactions_id_traceability(fitted_model, sample_feature_matrix):
    """Test 4: Transaction IDs preserved in exact sequence."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    assert list(res["transaction_id"]) == list(sample_feature_matrix["transaction_id"])


def test_score_transactions_score_range(fitted_model, sample_feature_matrix):
    """Test 5 & 6: Score is float64 in [0.0, 1.0]."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    assert res["score"].dtype == np.float64
    assert (res["score"] >= 0.0).all()
    assert (res["score"] <= 1.0).all()


def test_score_transactions_scores_finite(fitted_model, sample_feature_matrix):
    """Test 7: All emitted scores and metadata are finite."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    assert np.isfinite(res["score"].values).all()
    for meta in res["metadata"]:
        assert np.isfinite(meta["raw_score"])
        assert np.isfinite(meta["decision_function"])


def test_score_transactions_anomaly_flag_semantics(fitted_model, sample_feature_matrix):
    """Test 8: Outlier transaction (TX024) has highest score and is_flagged == True."""
    res = score_transactions(fitted_model, sample_feature_matrix)
    outlier = res[res["transaction_id"] == "TX024"].iloc[0]
    normal = res[res["transaction_id"] == "TX000"].iloc[0]

    assert outlier["score"] > normal["score"]
    assert bool(outlier["is_flagged"]) is True
    assert "Statistical outlier" in outlier["reason"]


def test_score_transactions_extra_columns_ignored(fitted_model, sample_feature_matrix):
    """Test 9: Extra metadata columns do not affect scoring."""
    df_extra = sample_feature_matrix.copy()
    df_extra["extra_junk"] = "audit_note"
    df_extra["unrelated_number"] = 12345.0

    res_normal = score_transactions(fitted_model, sample_feature_matrix)
    res_extra = score_transactions(fitted_model, df_extra)

    pd.testing.assert_frame_equal(res_normal, res_extra)


def test_score_transactions_missing_feature_column(fitted_model, sample_feature_matrix):
    """Test 10: Missing model feature column raises ValueError."""
    bad_df = sample_feature_matrix.drop(columns=["amount"])
    with pytest.raises(ValueError, match="missing feature columns"):
        score_transactions(fitted_model, bad_df)


def test_score_transactions_wrong_feature_dtype(fitted_model, sample_feature_matrix):
    """Test 11: String in numeric feature column raises ValueError."""
    bad_df = sample_feature_matrix.copy()
    bad_df["amount"] = "invalid_string"
    with pytest.raises(ValueError, match="must be numeric"):
        score_transactions(fitted_model, bad_df)


def test_score_transactions_non_finite_input(fitted_model, sample_feature_matrix):
    """Test 12: NaN or inf in feature matrix raises ValueError."""
    df_nan = sample_feature_matrix.copy()
    df_nan.loc[0, "amount"] = np.nan
    with pytest.raises(ValueError, match="contain non-finite values"):
        score_transactions(fitted_model, df_nan)

    df_inf = sample_feature_matrix.copy()
    df_inf.loc[0, "amount"] = np.inf
    with pytest.raises(ValueError, match="contain non-finite values"):
        score_transactions(fitted_model, df_inf)


def test_score_transactions_wrong_input_type(fitted_model):
    """Test 13: Non-DataFrame features raises TypeError."""
    with pytest.raises(TypeError, match="Expected features_df to be pd.DataFrame"):
        score_transactions(fitted_model, [{"transaction_id": "T1"}])


def test_score_transactions_wrong_model_type(sample_feature_matrix):
    """Test 14: Non-IsolationForest model raises TypeError."""
    with pytest.raises(TypeError, match="Expected model to be IsolationForest"):
        score_transactions("not_a_model", sample_feature_matrix)


def test_score_transactions_unfitted_model(sample_feature_matrix):
    """Test 15: Unfitted model raises ValueError."""
    unfitted = IsolationForest()
    with pytest.raises(ValueError, match="Model is not fitted"):
        score_transactions(unfitted, sample_feature_matrix)


def test_score_transactions_empty_dataframe(fitted_model, sample_feature_matrix):
    """Test 16: Empty DataFrame returns empty 6-column DataFrame."""
    empty_df = pd.DataFrame(columns=sample_feature_matrix.columns)
    res = score_transactions(fitted_model, empty_df)

    assert len(res) == 0
    assert list(res.columns) == EXPECTED_OUTPUT_COLUMNS
    assert res["is_flagged"].dtype == bool
    assert res["score"].dtype == np.float64


def test_score_transactions_single_transaction(fitted_model, sample_feature_matrix):
    """Test 17: A single transaction can be scored cleanly."""
    single_df = sample_feature_matrix.iloc[[0]].copy()
    res = score_transactions(fitted_model, single_df)

    assert len(res) == 1
    assert res["transaction_id"].iloc[0] == "TX000"
    assert np.isfinite(res["score"].iloc[0])


def test_score_transactions_column_order_invariance(fitted_model, sample_feature_matrix):
    """Test 18: Permuting feature column order in DataFrame yields identical scores."""
    cols = list(sample_feature_matrix.columns)
    np.random.default_rng(123).shuffle(cols)
    shuffled_df = sample_feature_matrix[cols]

    res_orig = score_transactions(fitted_model, sample_feature_matrix)
    res_shuffled = score_transactions(fitted_model, shuffled_df)

    pd.testing.assert_frame_equal(res_orig, res_shuffled)


def test_score_transactions_row_order_preservation(fitted_model, sample_feature_matrix):
    """Test 19: Shuffling rows yields output aligned with the shuffled input."""
    shuffled_rows = sample_feature_matrix.sample(frac=1.0, random_state=77).reset_index(drop=True)
    res = score_transactions(fitted_model, shuffled_rows)

    assert list(res["transaction_id"]) == list(shuffled_rows["transaction_id"])


def test_score_transactions_determinism(fitted_model, sample_feature_matrix):
    """Test 20: Scoring twice on identical data produces identical results."""
    res1 = score_transactions(fitted_model, sample_feature_matrix)
    res2 = score_transactions(fitted_model, sample_feature_matrix)

    pd.testing.assert_frame_equal(res1, res2)


def test_score_transactions_non_mutation(fitted_model, sample_feature_matrix):
    """Test 21: Input feature matrix is not mutated."""
    before = sample_feature_matrix.copy(deep=True)
    score_transactions(fitted_model, sample_feature_matrix)

    pd.testing.assert_frame_equal(sample_feature_matrix, before)


def test_score_transactions_raw_sklearn_model(sample_feature_matrix):
    """Test 22: Direct raw sklearn IsolationForest instance (without wrapper) works."""
    raw_model = IsolationForest(n_estimators=50, random_state=42)
    raw_model.fit(sample_feature_matrix[MODEL_FEATURE_COLUMNS])

    res = score_transactions(raw_model, sample_feature_matrix)
    assert len(res) == len(sample_feature_matrix)
    assert list(res.columns) == EXPECTED_OUTPUT_COLUMNS


def test_score_transactions_pipeline_integration_csv(tmp_path: Path):
    """Test 23: Complete CSV pipeline from raw file through scoring."""
    file_path = tmp_path / "ledger.csv"
    csv_content = (
        "Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n"
        "T1,01/04/2025,Office Supplies,Vendor Alpha,1000,Dr\n"
        "T2,02/04/2025,Office Supplies,Vendor Alpha,1100,Dr\n"
        "T3,03/04/2025,Office Supplies,Vendor Alpha,1050,Dr\n"
        "T4,04/04/2025,Office Supplies,Vendor Alpha,1200,Dr\n"
        "T5,30/04/2025,Office Supplies,Vendor Alpha,90000,Dr\n"
    )
    file_path.write_text(csv_content, encoding="utf-8")

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)
    features = engineer_features(df_deduped)

    model = train_isolation_forest(features, contamination=0.20, random_state=42)
    scores_df = score_transactions(model, features)

    assert len(scores_df) == 5
    assert list(scores_df["transaction_id"]) == ["T1", "T2", "T3", "T4", "T5"]
    outlier = scores_df[scores_df["transaction_id"] == "T5"].iloc[0]
    normal = scores_df[scores_df["transaction_id"] == "T1"].iloc[0]
    assert outlier["score"] > normal["score"]


def test_score_transactions_pipeline_integration_excel(tmp_path: Path):
    """Test 24: Complete Excel pipeline from raw file through scoring."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": [f"E{i}" for i in range(1, 7)],
        "Date": ["2025-05-01", "2025-05-02", "2025-05-03", "2025-05-04", "2025-05-05", "2025-05-31"],
        "Account": ["Consulting"] * 6,
        "Vendor": ["Client Corp"] * 6,
        "Amount": ["15,000", "16,000", "15,500", "17,000", "16,500", "500,000"],
        "Dr/Cr": ["Cr"] * 6,
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)
    features = engineer_features(df_deduped)

    model = train_isolation_forest(features, contamination=0.20, random_state=42)
    scores_df = score_transactions(model, features)

    assert len(scores_df) == 6
    outlier = scores_df[scores_df["transaction_id"] == "E6"].iloc[0]
    assert outlier["score"] > scores_df["score"].median()

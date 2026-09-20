"""
Independent Mathematical Verification Test Suite for Functions 11–15:
11. handle_missing_values
12. remove_exact_duplicates
13. compute_vendor_baseline
14. compute_account_pair_frequency
15. engineer_features

This module validates that:
1. Behavioral baseline calculations (mean, median, sample std, count) match exact pen-and-paper math.
2. Relational account-pair frequency counts match exact combinatorial enumeration.
3. Feature engineering column formulas (log_amount, zscore, ratios, pair count) match hand-computed values.
4. Missing, unknown, zero amounts, and single-transaction edge cases are mathematically sound.
5. Invariants (traceability, row conservation, non-mutation, determinism, zero inf/nan) hold strictly.
"""
import math
import numpy as np
import pandas as pd
import pytest

from backend.app.ingestion.loaders import (
    handle_missing_values,
    remove_exact_duplicates,
    compute_vendor_baseline,
    compute_account_pair_frequency,
)
from backend.app.processing.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    ALL_FEATURE_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    engineer_features,
)


@pytest.fixture
def manual_math_dataset() -> pd.DataFrame:
    """
    Manually crafted 5-transaction dataset with known mathematical properties:
    - ACME_SUPPLIES: 3 transactions (100, 200, 300) -> mean=200, median=200, sample std=100
    - SOLO_CONSULTANT: 1 transaction (500) -> mean=500, median=500, sample std=NaN
    - Unknown: 1 transaction (0) -> excluded from baselines, neutral imputation
    """
    return pd.DataFrame({
        "transaction_id": ["TXN001", "TXN002", "TXN003", "TXN004", "TXN005"],
        "entry_date": pd.to_datetime(["2025-01-31", "2025-02-15", "2025-02-28", "2025-03-10", "2025-03-15"]),
        "account_head": ["OFFICE_EXPENSE", "OFFICE_EXPENSE", "IT_EQUIPMENT", "CONSULTING_EXPENSE", "MISC_EXPENSE"],
        "counterparty_name": ["ACME_SUPPLIES", "ACME_SUPPLIES", "ACME_SUPPLIES", "SOLO_CONSULTANT", "Unknown"],
        "amount": [100.0, 200.0, 300.0, 500.0, 0.0],
        "debit_credit": ["Dr", "Dr", "Cr", "Dr", "Dr"],
    })


# =============================================================================
# 1. Independent Mathematical Verification: compute_vendor_baseline (Function 13)
# =============================================================================

def test_math_verify_vendor_baseline_manual_calculation(manual_math_dataset):
    """
    Manual Verification for compute_vendor_baseline on 5-row dataset:
    - ACME_SUPPLIES:
        amounts: [100.0, 200.0, 300.0]
        count = 3
        mean = (100 + 200 + 300) / 3 = 600 / 3 = 200.0
        median = sorted([100, 200, 300])[1] = 200.0
        sample variance (ddof=1) = [(-100)^2 + 0^2 + (100)^2] / (3 - 1) = 20000 / 2 = 10000.0
        sample std = sqrt(10000.0) = 100.0
    - SOLO_CONSULTANT:
        amounts: [500.0]
        count = 1
        mean = 500.0
        median = 500.0
        sample std = NaN (ddof=1 undefined for N=1)
    - Unknown:
        counterparty 'Unknown' must be completely excluded from baseline.
    - Output ordering:
        Alphabetical by counterparty_name: ['ACME_SUPPLIES', 'SOLO_CONSULTANT']
    """
    df = manual_math_dataset.copy()
    baseline = compute_vendor_baseline(df)

    assert len(baseline) == 2
    assert list(baseline.columns) == [
        "counterparty_name",
        "transaction_count",
        "mean_amount",
        "median_amount",
        "std_amount",
    ]

    # Row 0: ACME_SUPPLIES
    r0 = baseline.iloc[0]
    assert r0["counterparty_name"] == "ACME_SUPPLIES"
    assert r0["transaction_count"] == 3
    assert r0["mean_amount"] == 200.0
    assert r0["median_amount"] == 200.0
    assert pytest.approx(r0["std_amount"], rel=1e-9) == 100.0

    # Row 1: SOLO_CONSULTANT
    r1 = baseline.iloc[1]
    assert r1["counterparty_name"] == "SOLO_CONSULTANT"
    assert r1["transaction_count"] == 1
    assert r1["mean_amount"] == 500.0
    assert r1["median_amount"] == 500.0
    assert pd.isna(r1["std_amount"])

    # Verify 'Unknown' is not present
    assert "Unknown" not in baseline["counterparty_name"].values


def test_math_verify_vendor_baseline_skewed_distribution():
    """
    Manual Verification on 4-element skewed distribution:
    amounts: [10.0, 20.0, 30.0, 100.0]
    count = 4
    mean = (10 + 20 + 30 + 100) / 4 = 160 / 4 = 40.0
    median = (20 + 30) / 2 = 25.0
    sum of squared deviations = (-30)^2 + (-20)^2 + (-10)^2 + (+60)^2
                              = 900 + 400 + 100 + 3600 = 5000.0
    sample variance = 5000 / 3 = 1666.6666666666667
    sample std = sqrt(5000 / 3) = 40.824829046386306
    """
    df = pd.DataFrame({
        "counterparty_name": ["ALPHA"] * 4,
        "amount": [10.0, 20.0, 30.0, 100.0],
    })
    baseline = compute_vendor_baseline(df)

    assert len(baseline) == 1
    row = baseline.iloc[0]
    assert row["counterparty_name"] == "ALPHA"
    assert row["transaction_count"] == 4
    assert row["mean_amount"] == 40.0
    assert row["median_amount"] == 25.0
    expected_std = math.sqrt(5000.0 / 3.0)
    assert pytest.approx(row["std_amount"], rel=1e-9) == expected_std


# =============================================================================
# 2. Independent Mathematical Verification: compute_account_pair_frequency (Function 14)
# =============================================================================

def test_math_verify_account_pair_frequency_manual_calculation(manual_math_dataset):
    """
    Manual Verification for compute_account_pair_frequency on 5-row dataset:
    Combinations:
    - ('OFFICE_EXPENSE', 'ACME_SUPPLIES'): TXN001, TXN002 -> count = 2
    - ('IT_EQUIPMENT', 'ACME_SUPPLIES'): TXN003 -> count = 1
    - ('CONSULTING_EXPENSE', 'SOLO_CONSULTANT'): TXN004 -> count = 1
    - ('MISC_EXPENSE', 'Unknown'): TXN005 -> counterparty is 'Unknown', EXCLUDED.

    Deterministic sorting:
    Row 0: ('CONSULTING_EXPENSE', 'SOLO_CONSULTANT') -> 1
    Row 1: ('IT_EQUIPMENT', 'ACME_SUPPLIES') -> 1
    Row 2: ('OFFICE_EXPENSE', 'ACME_SUPPLIES') -> 2
    """
    df = manual_math_dataset.copy()
    pair_freq = compute_account_pair_frequency(df)

    assert len(pair_freq) == 3
    assert list(pair_freq.columns) == ["account_head", "counterparty_name", "pair_transaction_count"]

    # Verify deterministic ordering and exact counts
    assert pair_freq.iloc[0]["account_head"] == "CONSULTING_EXPENSE"
    assert pair_freq.iloc[0]["counterparty_name"] == "SOLO_CONSULTANT"
    assert pair_freq.iloc[0]["pair_transaction_count"] == 1

    assert pair_freq.iloc[1]["account_head"] == "IT_EQUIPMENT"
    assert pair_freq.iloc[1]["counterparty_name"] == "ACME_SUPPLIES"
    assert pair_freq.iloc[1]["pair_transaction_count"] == 1

    assert pair_freq.iloc[2]["account_head"] == "OFFICE_EXPENSE"
    assert pair_freq.iloc[2]["counterparty_name"] == "ACME_SUPPLIES"
    assert pair_freq.iloc[2]["pair_transaction_count"] == 2

    # Verify 'Unknown' excluded
    assert "Unknown" not in pair_freq["counterparty_name"].values


# =============================================================================
# 3. Independent Mathematical Verification: engineer_features (Function 15)
# =============================================================================

def test_math_verify_engineer_features_all_18_columns_exact(manual_math_dataset):
    """
    Exhaustive verification of all 18 output columns for the 5-row dataset against
    hand-computed mathematical constants.
    """
    df = manual_math_dataset.copy()
    features = engineer_features(df)

    assert len(features) == 5
    assert len(features.columns) == 18
    assert list(features.columns) == ALL_FEATURE_COLUMNS

    # TXN001
    t1 = features.iloc[0]
    assert t1["transaction_id"] == "TXN001"
    assert t1["amount"] == 100.0
    assert pytest.approx(t1["log_amount"], rel=1e-9) == math.log1p(100.0)
    assert t1["is_debit"] == 1
    assert t1["entry_year"] == 2025
    assert t1["entry_month"] == 1
    assert t1["entry_day"] == 31
    assert t1["entry_dayofweek"] == 4
    assert t1["is_month_end"] == 1
    assert t1["has_vendor_baseline"] == 1
    assert t1["vendor_transaction_count"] == 3
    assert t1["vendor_mean_amount"] == 200.0
    assert t1["vendor_median_amount"] == 200.0
    assert pytest.approx(t1["vendor_std_amount"], rel=1e-9) == 100.0
    assert pytest.approx(t1["amount_to_vendor_mean_ratio"], rel=1e-9) == 0.5
    assert pytest.approx(t1["amount_to_vendor_median_ratio"], rel=1e-9) == 0.5
    assert pytest.approx(t1["vendor_amount_zscore"], rel=1e-9) == -1.0
    assert t1["pair_transaction_count"] == 2

    # TXN002
    t2 = features.iloc[1]
    assert t2["transaction_id"] == "TXN002"
    assert t2["amount"] == 200.0
    assert pytest.approx(t2["log_amount"], rel=1e-9) == math.log1p(200.0)
    assert t2["is_debit"] == 1
    assert t2["entry_year"] == 2025
    assert t2["entry_month"] == 2
    assert t2["entry_day"] == 15
    assert t2["entry_dayofweek"] == 5
    assert t2["is_month_end"] == 0
    assert t2["has_vendor_baseline"] == 1
    assert t2["vendor_transaction_count"] == 3
    assert t2["vendor_mean_amount"] == 200.0
    assert t2["vendor_median_amount"] == 200.0
    assert pytest.approx(t2["vendor_std_amount"], rel=1e-9) == 100.0
    assert pytest.approx(t2["amount_to_vendor_mean_ratio"], rel=1e-9) == 1.0
    assert pytest.approx(t2["amount_to_vendor_median_ratio"], rel=1e-9) == 1.0
    assert pytest.approx(t2["vendor_amount_zscore"], rel=1e-9) == 0.0
    assert t2["pair_transaction_count"] == 2

    # TXN003
    t3 = features.iloc[2]
    assert t3["transaction_id"] == "TXN003"
    assert t3["amount"] == 300.0
    assert pytest.approx(t3["log_amount"], rel=1e-9) == math.log1p(300.0)
    assert t3["is_debit"] == 0
    assert t3["entry_year"] == 2025
    assert t3["entry_month"] == 2
    assert t3["entry_day"] == 28
    assert t3["entry_dayofweek"] == 4
    assert t3["is_month_end"] == 1
    assert t3["has_vendor_baseline"] == 1
    assert t3["vendor_transaction_count"] == 3
    assert t3["vendor_mean_amount"] == 200.0
    assert t3["vendor_median_amount"] == 200.0
    assert pytest.approx(t3["vendor_std_amount"], rel=1e-9) == 100.0
    assert pytest.approx(t3["amount_to_vendor_mean_ratio"], rel=1e-9) == 1.5
    assert pytest.approx(t3["amount_to_vendor_median_ratio"], rel=1e-9) == 1.5
    assert pytest.approx(t3["vendor_amount_zscore"], rel=1e-9) == 1.0
    assert t3["pair_transaction_count"] == 1

    # TXN004
    t4 = features.iloc[3]
    assert t4["transaction_id"] == "TXN004"
    assert t4["amount"] == 500.0
    assert pytest.approx(t4["log_amount"], rel=1e-9) == math.log1p(500.0)
    assert t4["is_debit"] == 1
    assert t4["entry_year"] == 2025
    assert t4["entry_month"] == 3
    assert t4["entry_day"] == 10
    assert t4["entry_dayofweek"] == 0
    assert t4["is_month_end"] == 0
    assert t4["has_vendor_baseline"] == 1
    assert t4["vendor_transaction_count"] == 1
    assert t4["vendor_mean_amount"] == 500.0
    assert t4["vendor_median_amount"] == 500.0
    assert t4["vendor_std_amount"] == 0.0
    assert pytest.approx(t4["amount_to_vendor_mean_ratio"], rel=1e-9) == 1.0
    assert pytest.approx(t4["amount_to_vendor_median_ratio"], rel=1e-9) == 1.0
    assert t4["vendor_amount_zscore"] == 0.0
    assert t4["pair_transaction_count"] == 1

    # TXN005
    t5 = features.iloc[4]
    assert t5["transaction_id"] == "TXN005"
    assert t5["amount"] == 0.0
    assert t5["log_amount"] == 0.0
    assert t5["is_debit"] == 1
    assert t5["entry_year"] == 2025
    assert t5["entry_month"] == 3
    assert t5["entry_day"] == 15
    assert t5["entry_dayofweek"] == 5
    assert t5["is_month_end"] == 0
    assert t5["has_vendor_baseline"] == 0
    assert t5["vendor_transaction_count"] == 0
    assert t5["vendor_mean_amount"] == 0.0
    assert t5["vendor_median_amount"] == 0.0
    assert t5["vendor_std_amount"] == 0.0
    assert t5["amount_to_vendor_mean_ratio"] == 1.0
    assert t5["amount_to_vendor_median_ratio"] == 1.0
    assert t5["vendor_amount_zscore"] == 0.0
    assert t5["pair_transaction_count"] == 0


# =============================================================================
# 4. Edge Cases: Missing / Unknown Counterparties & Single Transactions
# =============================================================================

def test_math_verify_unknown_counterparty_with_nonzero_amount():
    """
    Verify that an Unknown counterparty with non-zero amount has:
    - has_vendor_baseline = 0
    - vendor_transaction_count = 0
    - vendor_mean_amount = raw_amount (imputed neutrally)
    - vendor_median_amount = raw_amount (imputed neutrally)
    - vendor_std_amount = 0.0
    - amount_to_vendor_mean_ratio = 1.0
    - amount_to_vendor_median_ratio = 1.0
    - vendor_amount_zscore = 0.0
    - pair_transaction_count = 0
    """
    df = pd.DataFrame({
        "transaction_id": ["TXN_UNK"],
        "entry_date": pd.to_datetime(["2025-06-15"]),
        "account_head": ["MISC"],
        "counterparty_name": ["Unknown"],
        "amount": [2500.0],
        "debit_credit": ["Dr"],
    })
    features = engineer_features(df)
    row = features.iloc[0]

    assert row["has_vendor_baseline"] == 0
    assert row["vendor_transaction_count"] == 0
    assert row["vendor_mean_amount"] == 2500.0
    assert row["vendor_median_amount"] == 2500.0
    assert row["vendor_std_amount"] == 0.0
    assert row["amount_to_vendor_mean_ratio"] == 1.0
    assert row["amount_to_vendor_median_ratio"] == 1.0
    assert row["vendor_amount_zscore"] == 0.0
    assert row["pair_transaction_count"] == 0


def test_math_verify_single_transaction_vendor_mathematical_safety():
    """
    Single transaction vendor:
    N=1 -> std_amount is NaN in Function 13.
    In Function 15:
    - vendor_std_amount filled to 0.0
    - vendor_amount_zscore returns 0.0 (not inf or nan)
    - amount_to_vendor_mean_ratio is 1.0
    - amount_to_vendor_median_ratio is 1.0
    """
    df = pd.DataFrame({
        "transaction_id": ["TXN_SOLO"],
        "entry_date": pd.to_datetime(["2025-07-01"]),
        "account_head": ["LEGAL"],
        "counterparty_name": ["SOLO_LAWYER"],
        "amount": [15000.0],
        "debit_credit": ["Dr"],
    })
    features = engineer_features(df)
    row = features.iloc[0]

    assert row["has_vendor_baseline"] == 1
    assert row["vendor_transaction_count"] == 1
    assert row["vendor_mean_amount"] == 15000.0
    assert row["vendor_median_amount"] == 15000.0
    assert row["vendor_std_amount"] == 0.0
    assert row["amount_to_vendor_mean_ratio"] == 1.0
    assert row["amount_to_vendor_median_ratio"] == 1.0
    assert row["vendor_amount_zscore"] == 0.0
    assert row["pair_transaction_count"] == 1


def test_math_verify_zero_amount_with_multitransaction_vendor():
    """
    Vendor with two transactions: amounts [0.0, 100.0].
    mean = (0 + 100) / 2 = 50.0
    median = (0 + 100) / 2 = 50.0
    deviations: (0 - 50) = -50, (100 - 50) = +50
    squared sum = 2500 + 2500 = 5000
    sample variance = 5000 / (2 - 1) = 5000.0
    sample std = sqrt(5000.0) = 70.71067811865476

    For amount = 0.0:
      mean_ratio = 0.0 / 50.0 = 0.0
      median_ratio = 0.0 / 50.0 = 0.0
      zscore = (0 - 50) / 70.71067811865476 = -0.7071067811865475

    For amount = 100.0:
      mean_ratio = 100.0 / 50.0 = 2.0
      median_ratio = 100.0 / 50.0 = 2.0
      zscore = (100 - 50) / 70.71067811865476 = +0.7071067811865475
    """
    df = pd.DataFrame({
        "transaction_id": ["T_ZERO", "T_HUNDRED"],
        "entry_date": pd.to_datetime(["2025-05-01", "2025-05-02"]),
        "account_head": ["SALES", "SALES"],
        "counterparty_name": ["CUSTOMER_X", "CUSTOMER_X"],
        "amount": [0.0, 100.0],
        "debit_credit": ["Cr", "Cr"],
    })
    features = engineer_features(df)

    expected_std = math.sqrt(5000.0)

    # T_ZERO
    r0 = features.iloc[0]
    assert r0["transaction_id"] == "T_ZERO"
    assert r0["amount"] == 0.0
    assert r0["log_amount"] == 0.0
    assert r0["vendor_mean_amount"] == 50.0
    assert r0["vendor_median_amount"] == 50.0
    assert pytest.approx(r0["vendor_std_amount"], rel=1e-9) == expected_std
    assert r0["amount_to_vendor_mean_ratio"] == 0.0
    assert r0["amount_to_vendor_median_ratio"] == 0.0
    assert pytest.approx(r0["vendor_amount_zscore"], rel=1e-9) == -50.0 / expected_std

    # T_HUNDRED
    r1 = features.iloc[1]
    assert r1["transaction_id"] == "T_HUNDRED"
    assert r1["amount"] == 100.0
    assert pytest.approx(r1["log_amount"], rel=1e-9) == math.log1p(100.0)
    assert r1["amount_to_vendor_mean_ratio"] == 2.0
    assert r1["amount_to_vendor_median_ratio"] == 2.0
    assert pytest.approx(r1["vendor_amount_zscore"], rel=1e-9) == +50.0 / expected_std


# =============================================================================
# 5. Traceability, Conservation & Immutability Invariants
# =============================================================================

def test_math_verify_transaction_id_preservation_and_no_row_loss(manual_math_dataset):
    """
    Verify:
    1. Output row count exactly equals input row count (5 == 5). No row loss or multiplication.
    2. Output transaction_id series matches input transaction_id series exactly in order and values.
    3. Output index is continuous 0..N-1.
    """
    df = manual_math_dataset.copy()
    features = engineer_features(df)

    assert len(features) == len(df)
    assert list(features["transaction_id"]) == list(df["transaction_id"])
    assert list(features.index) == list(range(len(df)))


def test_math_verify_input_non_mutation(manual_math_dataset):
    """
    Verify strict immutability:
    Input DataFrame must remain completely identical before and after calling all functions.
    """
    original = manual_math_dataset.copy()
    clone = manual_math_dataset.copy()

    _ = compute_vendor_baseline(clone)
    pd.testing.assert_frame_equal(clone, original)

    _ = compute_account_pair_frequency(clone)
    pd.testing.assert_frame_equal(clone, original)

    _ = engineer_features(clone)
    pd.testing.assert_frame_equal(clone, original)


def test_math_verify_deterministic_output(manual_math_dataset):
    """
    Verify determinism:
    Multiple executions on identical data produce bit-for-bit identical DataFrames.
    """
    res1 = engineer_features(manual_math_dataset)
    res2 = engineer_features(manual_math_dataset)

    pd.testing.assert_frame_equal(res1, res2)


def test_math_verify_no_infinite_or_nan_values(manual_math_dataset):
    """
    Verify that 100% of model feature values are finite numbers (no NaN, inf, -inf).
    """
    features = engineer_features(manual_math_dataset)
    numeric_features = features[MODEL_FEATURE_COLUMNS]

    assert not numeric_features.isna().any().any(), "Found NaN in numerical features"
    assert np.isfinite(numeric_features.to_numpy()).all(), "Found infinite values in numerical features"


# =============================================================================
# 6. Function 11: handle_missing_values Verification
# =============================================================================

def test_math_verify_handle_missing_values_rules():
    """
    Verify handle_missing_values rules:
    - Critical fields (transaction_id, entry_date, account_head, amount): row dropped if missing.
    - debit_credit: filled with 'Dr'.
    - currency: filled with 'INR'.
    - counterparty_name: empty or None filled with 'Unknown'.
    - Optional audit metadata (narration, reference_no): missingness preserved.
    - Zero amount: NOT dropped.
    """
    raw_df = pd.DataFrame({
        "transaction_id": ["T1", None, "T3", "T4", "T5", "T6"],
        "entry_date": pd.to_datetime(["2025-01-01", "2025-01-02", None, "2025-01-04", "2025-01-05", "2025-01-06"]),
        "account_head": ["BANK", "BANK", "BANK", None, "CASH", "BANK"],
        "amount": [100.0, 200.0, 300.0, 400.0, None, 0.0],
        "debit_credit": [None, "Cr", "Dr", "Dr", "Dr", None],
        "currency": [None, "USD", "INR", "INR", "INR", None],
        "counterparty_name": [None, "VENDOR_A", "", "VENDOR_B", "VENDOR_C", None],
        "narration": [None, "Payment", None, None, None, None],
    })

    cleaned = handle_missing_values(raw_df)

    assert len(cleaned) == 2
    assert list(cleaned["transaction_id"]) == ["T1", "T6"]

    # Check T1
    t1 = cleaned.iloc[0]
    assert t1["debit_credit"] == "Dr"
    assert t1["currency"] == "INR"
    assert t1["counterparty_name"] == "Unknown"
    assert pd.isna(t1["narration"])

    # Check T6
    t6 = cleaned.iloc[1]
    assert t6["amount"] == 0.0
    assert t6["debit_credit"] == "Dr"
    assert t6["currency"] == "INR"
    assert t6["counterparty_name"] == "Unknown"

    # Verify input DataFrame non-mutation
    assert raw_df["transaction_id"].isna().sum() == 1


# =============================================================================
# 7. Function 12: remove_exact_duplicates Verification
# =============================================================================

def test_math_verify_remove_exact_duplicates_rules():
    """
    Verify remove_exact_duplicates rules:
    - Drops identical rows across all columns, keeping first occurrence.
    - Preserves near-duplicates with different transaction_id or different amount.
    - Resets continuous index.
    - Preserves input immutability.
    """
    raw_df = pd.DataFrame({
        "transaction_id": ["T1", "T1", "T2", "T3"],
        "entry_date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01"]),
        "account_head": ["BANK", "BANK", "BANK", "BANK"],
        "counterparty_name": ["VENDOR_A", "VENDOR_A", "VENDOR_A", "VENDOR_A"],
        "amount": [100.0, 100.0, 100.0, 100.01],
        "debit_credit": ["Dr", "Dr", "Dr", "Dr"],
    })

    deduped = remove_exact_duplicates(raw_df)

    assert len(deduped) == 3
    assert list(deduped["transaction_id"]) == ["T1", "T2", "T3"]
    assert list(deduped.index) == [0, 1, 2]

    # Verify input DataFrame non-mutation
    assert len(raw_df) == 4

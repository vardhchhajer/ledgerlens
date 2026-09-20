from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.app.ingestion.loaders import (
    load_csv,
    load_excel,
    map_columns_to_schema,
    parse_tally_xml,
    standardize_dates,
    standardize_amounts,
    normalize_account_names,
    validate_schema,
    handle_missing_values,
    remove_exact_duplicates,
)
from backend.app.processing.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    ALL_FEATURE_COLUMNS,
    engineer_features,
)


def _create_standard_df() -> pd.DataFrame:
    """Helper to create a standard cleaned canonical transaction DataFrame."""
    return pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-30", "2025-05-31"]),
        "account_head": ["OFFICE SUPPLIES", "OFFICE SUPPLIES", "OFFICE SUPPLIES", "RENT EXPENSE"],
        "counterparty_name": ["ABC STATIONERS", "ABC STATIONERS", "XYZ TRADERS", "ABC PROPERTIES"],
        "amount": [1000.0, 1200.0, 5000.0, 20000.0],
        "debit_credit": ["Dr", "Dr", "Dr", "Cr"],
    })


def test_engineer_features_basic_structure():
    """Test 1: Output DataFrame has exactly 18 columns, correct names, and matching row count."""
    df = _create_standard_df()
    features = engineer_features(df)

    assert len(features) == len(df)
    assert len(features.columns) == 18
    assert list(features.columns) == ALL_FEATURE_COLUMNS
    assert "transaction_id" not in MODEL_FEATURE_COLUMNS
    assert len(MODEL_FEATURE_COLUMNS) == 17


def test_engineer_features_amount_and_log_amount():
    """Test 2: Amounts are preserved and log_amount matches log1p(amount)."""
    df = _create_standard_df()
    features = engineer_features(df)

    assert (features["amount"] == df["amount"]).all()
    assert np.allclose(features["log_amount"], np.log1p(df["amount"]))


def test_engineer_features_temporal_calendar():
    """Test 3: Temporal calendar features (year, month, day, dayofweek) are extracted accurately."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),  # Tuesday
        "account_head": ["BANK"],
        "counterparty_name": ["ABC"],
        "amount": [100.0],
        "debit_credit": ["Dr"],
    })
    features = engineer_features(df)

    assert features.iloc[0]["entry_year"] == 2025
    assert features.iloc[0]["entry_month"] == 4
    assert features.iloc[0]["entry_day"] == 1
    assert features.iloc[0]["entry_dayofweek"] == 1  # 0=Mon, 1=Tue


def test_engineer_features_is_month_end():
    """Test 4: is_month_end flag accurately detects calendar month-end dates."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "entry_date": pd.to_datetime(["2025-04-30", "2025-04-29", "2025-02-28"]),
        "account_head": ["BANK", "BANK", "BANK"],
        "counterparty_name": ["ABC", "ABC", "ABC"],
        "amount": [100.0, 200.0, 300.0],
        "debit_credit": ["Dr", "Dr", "Dr"],
    })
    features = engineer_features(df)

    assert features.iloc[0]["is_month_end"] == 1  # April 30 is month end
    assert features.iloc[1]["is_month_end"] == 0  # April 29 is not
    assert features.iloc[2]["is_month_end"] == 1  # Feb 28 is month end in 2025


def test_engineer_features_debit_credit_encoding():
    """Test 5: Debit/Credit binary encoding (Dr=1, Cr=0, case-insensitive)."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4"],
        "entry_date": pd.to_datetime(["2025-04-01"] * 4),
        "account_head": ["BANK"] * 4,
        "counterparty_name": ["ABC"] * 4,
        "amount": [100.0] * 4,
        "debit_credit": ["Dr", "Cr", "dr", "CR"],
    })
    features = engineer_features(df)

    assert list(features["is_debit"]) == [1, 0, 1, 0]


def test_engineer_features_vendor_baseline_integration():
    """Test 6: Accurately enriches transactions with Function 13 vendor baseline metrics."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
        "account_head": ["EXPENSE", "EXPENSE"],
        "counterparty_name": ["SUPPLIER A", "SUPPLIER A"],
        "amount": [10000.0, 20000.0],
        "debit_credit": ["Dr", "Dr"],
    })
    features = engineer_features(df)

    assert features.iloc[0]["has_vendor_baseline"] == 1
    assert features.iloc[0]["vendor_transaction_count"] == 2
    assert features.iloc[0]["vendor_mean_amount"] == 15000.0
    assert features.iloc[0]["vendor_median_amount"] == 15000.0
    assert features.iloc[0]["amount_to_vendor_mean_ratio"] == pytest.approx(10000.0 / 15000.0)
    assert features.iloc[1]["amount_to_vendor_mean_ratio"] == pytest.approx(20000.0 / 15000.0)


def test_engineer_features_account_pair_integration():
    """Test 7: Accurately enriches transactions with Function 14 pair frequency."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "entry_date": pd.to_datetime(["2025-04-01"] * 3),
        "account_head": ["EXPENSE", "EXPENSE", "RENT"],
        "counterparty_name": ["ABC", "ABC", "ABC"],
        "amount": [100.0, 200.0, 300.0],
        "debit_credit": ["Dr", "Dr", "Dr"],
    })
    features = engineer_features(df)

    assert features.iloc[0]["pair_transaction_count"] == 2
    assert features.iloc[1]["pair_transaction_count"] == 2
    assert features.iloc[2]["pair_transaction_count"] == 1


def test_engineer_features_unknown_counterparty_neutrality():
    """Test 8: Unknown counterparty receives neutral baseline ratios and 0 count."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["DEPRECIATION"],
        "counterparty_name": ["Unknown"],
        "amount": [5000.0],
        "debit_credit": ["Dr"],
    })
    features = engineer_features(df)

    row = features.iloc[0]
    assert row["has_vendor_baseline"] == 0
    assert row["vendor_transaction_count"] == 0
    assert row["amount_to_vendor_mean_ratio"] == 1.0
    assert row["amount_to_vendor_median_ratio"] == 1.0
    assert row["vendor_amount_zscore"] == 0.0
    assert row["pair_transaction_count"] == 0


def test_engineer_features_single_transaction_vendor_finite():
    """Test 9: Single-transaction vendor with NaN std produces finite 0.0 zscore and 0.0 std."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["CONSULTING"],
        "counterparty_name": ["SOLO CONSULTANT"],
        "amount": [10000.0],
        "debit_credit": ["Dr"],
    })
    features = engineer_features(df)

    row = features.iloc[0]
    assert row["has_vendor_baseline"] == 1
    assert row["vendor_transaction_count"] == 1
    assert row["vendor_std_amount"] == 0.0
    assert row["vendor_amount_zscore"] == 0.0
    assert np.isfinite(row["vendor_amount_zscore"])


def test_engineer_features_zero_amount():
    """Test 10: Zero amount produces finite log_amount and safe ratios."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["BANK"],
        "counterparty_name": ["BANK OF INDIA"],
        "amount": [0.0],
        "debit_credit": ["Dr"],
    })
    features = engineer_features(df)

    row = features.iloc[0]
    assert row["amount"] == 0.0
    assert row["log_amount"] == 0.0
    assert np.isfinite(row["amount_to_vendor_mean_ratio"])
    assert np.isfinite(row["amount_to_vendor_median_ratio"])


def test_engineer_features_no_infinite_or_nan_values():
    """Test 11: Invariant: every numerical model feature must be finite (no inf, -inf, or NaN)."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4", "T5"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03", "2025-04-04", "2025-04-05"]),
        "account_head": ["ACC1", "ACC2", "ACC3", "ACC1", "ACC2"],
        "counterparty_name": ["VEND1", "VEND1", "Unknown", "VEND2", "VEND3"],
        "amount": [0.0, 100000.0, 50.0, 1000.0, 25000.0],
        "debit_credit": ["Dr", "Cr", "Dr", "Cr", "Dr"],
    })
    features = engineer_features(df)

    for col in MODEL_FEATURE_COLUMNS:
        assert np.isfinite(features[col]).all(), f"Column '{col}' contained non-finite values!"


def test_engineer_features_empty_dataframe():
    """Test 12: Empty DataFrame returns empty DataFrame with 18 canonical columns."""
    df = pd.DataFrame(columns=[
        "transaction_id", "entry_date", "account_head", "counterparty_name", "amount", "debit_credit"
    ])
    features = engineer_features(df)

    assert features.empty
    assert list(features.columns) == ALL_FEATURE_COLUMNS


def test_engineer_features_missing_required_column():
    """Test 13: Missing any required input column raises ValueError."""
    df = _create_standard_df().drop(columns=["amount"])
    with pytest.raises(ValueError, match="missing required column: 'amount'"):
        engineer_features(df)


def test_engineer_features_invalid_input_type():
    """Test 14: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        engineer_features("invalid")


def test_engineer_features_non_mutation():
    """Test 15: Input DataFrame is completely unmodified."""
    df = _create_standard_df()
    before = df.copy(deep=True)

    engineer_features(df)

    pd.testing.assert_frame_equal(df, before)


def test_engineer_features_determinism():
    """Test 16: Repeated runs yield identical feature matrices."""
    df = _create_standard_df()

    f1 = engineer_features(df)
    f2 = engineer_features(df)

    pd.testing.assert_frame_equal(f1, f2)


def test_engineer_features_hand_worked_example():
    """Test 17: Verifies exact hand-worked example from the design specification."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4", "T5"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-30", "2025-05-31", "2025-05-31"]),
        "account_head": ["OFFICE SUPPLIES", "OFFICE SUPPLIES", "OFFICE SUPPLIES", "RENT EXPENSE", "BANK CHARGES"],
        "counterparty_name": ["ABC STATIONERS", "ABC STATIONERS", "XYZ TRADERS", "ABC PROPERTIES", "Unknown"],
        "amount": [1000.0, 1200.0, 5000.0, 20000.0, 50.0],
        "debit_credit": ["Dr", "Dr", "Dr", "Dr", "Dr"],
    })
    features = engineer_features(df)

    # Check T1 (Known vendor with variance)
    t1 = features[features["transaction_id"] == "T1"].iloc[0]
    assert t1["amount"] == 1000.0
    assert t1["has_vendor_baseline"] == 1
    assert t1["vendor_transaction_count"] == 2
    assert t1["vendor_mean_amount"] == 1100.0
    assert t1["is_month_end"] == 0
    assert t1["pair_transaction_count"] == 2

    # Check T3 (Month end date)
    t3 = features[features["transaction_id"] == "T3"].iloc[0]
    assert t3["is_month_end"] == 1
    assert t3["vendor_transaction_count"] == 1
    assert t3["pair_transaction_count"] == 1

    # Check T5 (Unknown counterparty)
    t5 = features[features["transaction_id"] == "T5"].iloc[0]
    assert t5["has_vendor_baseline"] == 0
    assert t5["vendor_transaction_count"] == 0
    assert t5["amount_to_vendor_mean_ratio"] == 1.0
    assert t5["vendor_amount_zscore"] == 0.0
    assert t5["pair_transaction_count"] == 0


def test_integration_pipeline_csv(tmp_path: Path):
    """Test 18: Full pipeline CSV through engineer_features."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'T1,01/04/2025,Office Supplies,"stationery mart pvt. ltd.","₹10,000",Dr\n'
        'T2,02/04/2025,Office Supplies,"stationery mart pvt ltd","₹12,000",Dr\n'
        'T3,30/04/2025,Consulting,"office client ltd.","₹50,000",Cr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    features = engineer_features(df_deduped)

    assert len(features) == 3
    assert len(features.columns) == 18
    assert np.isfinite(features[MODEL_FEATURE_COLUMNS]).all().all()


def test_integration_pipeline_excel(tmp_path: Path):
    """Test 19: Full pipeline Excel through engineer_features."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1", "E2"],
        "Date": ["2025-05-01", "2025-05-31"],
        "Account": ["Consulting", "Consulting"],
        "Vendor": ["Client Corp", "Client Corp"],
        "Amount": ["15,000", "25,000"],
        "Dr/Cr": ["Cr", "Cr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    features = engineer_features(df_deduped)

    assert len(features) == 2
    assert features.iloc[1]["is_month_end"] == 1
    assert np.isfinite(features[MODEL_FEATURE_COLUMNS]).all().all()


def test_integration_pipeline_tally(tmp_path: Path):
    """Test 20: Full pipeline Tally XML through engineer_features."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250430</DATE>"
        "<VOUCHERNUMBER>V100</VOUCHERNUMBER>"
        "<PARTYLEDGERNAME>Tech Supplier Ltd</PARTYLEDGERNAME>"
        "<ALLLEDGERENTRIES.LIST>"
        "<LEDGERNAME>Rent Expense</LEDGERNAME>"
        "<AMOUNT>-25000</AMOUNT>"
        "<ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>"
        "</ALLLEDGERENTRIES.LIST>"
        "</VOUCHER></BODY></ENVELOPE>",
        encoding="utf-8"
    )

    df_raw = parse_tally_xml(file_path)
    df_mapped = map_columns_to_schema(df_raw, "tally_xml")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    features = engineer_features(df_deduped)

    assert len(features) == 1
    assert features.iloc[0]["is_month_end"] == 1
    assert features.iloc[0]["amount"] == 25000.0
    assert np.isfinite(features[MODEL_FEATURE_COLUMNS]).all().all()

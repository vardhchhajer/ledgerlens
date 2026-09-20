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
    generate_ingestion_report,
    handle_missing_values,
)


def _create_sample_df() -> pd.DataFrame:
    """Helper to create a standard sample DataFrame."""
    return pd.DataFrame({
        "transaction_id": ["TX001", "TX002", "TX003"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03"]),
        "account_head": ["BANK ACCOUNT", "SALES ACCOUNT", "RENT EXPENSE"],
        "amount": [10000.0, 25000.0, 5000.0],
        "debit_credit": ["Dr", "Cr", "Dr"],
        "counterparty_name": ["ABC LTD", "XYZ CORP", None],
        "narration": ["Rent April", None, "Consulting"],
        "reference_no": ["INV-001", None, None],
        "currency": ["INR", "INR", "INR"],
    })


def test_handle_missing_values_fully_complete():
    """Test 1: Fully complete DataFrame survives intact with placeholders applied to nulls."""
    df = _create_sample_df()
    res = handle_missing_values(df)

    assert len(res) == 3
    assert list(res["transaction_id"]) == ["TX001", "TX002", "TX003"]
    assert res.iloc[2]["counterparty_name"] == "Unknown"
    assert pd.isna(res.iloc[1]["narration"])
    assert pd.isna(res.iloc[1]["reference_no"])


def test_handle_missing_values_missing_amount_rejected():
    """Test 2: Rows missing monetary amounts are dropped, never fabricated."""
    df = _create_sample_df()
    df.loc[1, "amount"] = np.nan

    res = handle_missing_values(df)

    assert len(res) == 2
    assert list(res["transaction_id"]) == ["TX001", "TX003"]
    assert list(res["amount"]) == [10000.0, 5000.0]


def test_handle_missing_values_no_zero_imputation_for_amount():
    """Test 3: Confirms missing amount is rejected rather than converted to 0.0."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["Cash"],
        "amount": [np.nan],
        "debit_credit": ["Dr"],
    })

    res = handle_missing_values(df)
    assert len(res) == 0  # Dropped! Not converted to 0.0


def test_handle_missing_values_missing_date_rejected():
    """Test 4: Rows missing entry_date are dropped, never filled with today."""
    df = _create_sample_df()
    df.loc[0, "entry_date"] = pd.NaT

    res = handle_missing_values(df)

    assert len(res) == 2
    assert list(res["transaction_id"]) == ["TX002", "TX003"]


def test_handle_missing_values_missing_transaction_id_rejected():
    """Test 5: Rows missing transaction_id are dropped to protect audit traceability."""
    df = _create_sample_df()
    df.loc[2, "transaction_id"] = None

    res = handle_missing_values(df)

    assert len(res) == 2
    assert list(res["transaction_id"]) == ["TX001", "TX002"]


def test_handle_missing_values_missing_account_head_rejected():
    """Test 6: Rows missing account_head are dropped, never guessed."""
    df = _create_sample_df()
    df.loc[1, "account_head"] = None

    res = handle_missing_values(df)

    assert len(res) == 2
    assert list(res["transaction_id"]) == ["TX001", "TX003"]


def test_handle_missing_values_missing_counterparty_placeholder():
    """Test 7: Missing or empty counterparty_name becomes 'Unknown' to aid downstream grouping."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
        "account_head": ["Bank", "Cash"],
        "amount": [100.0, 200.0],
        "debit_credit": ["Dr", "Cr"],
        "counterparty_name": [None, ""],
    })

    res = handle_missing_values(df)

    assert len(res) == 2
    assert res.iloc[0]["counterparty_name"] == "Unknown"
    assert res.iloc[1]["counterparty_name"] == "Unknown"


def test_handle_missing_values_optional_metadata_preserved_as_null():
    """Test 8: Optional metadata fields remain missing (None/NaN/NaT) without fabrication."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["Bank"],
        "amount": [100.0],
        "debit_credit": ["Dr"],
        "narration": [None],
        "reference_no": [None],
        "counterparty_gstin": [None],
        "account_group": [None],
    })

    res = handle_missing_values(df)

    assert len(res) == 1
    assert pd.isna(res.iloc[0]["narration"])
    assert pd.isna(res.iloc[0]["reference_no"])
    assert pd.isna(res.iloc[0]["counterparty_gstin"])
    assert pd.isna(res.iloc[0]["account_group"])


def test_handle_missing_values_missing_debit_credit_default_dr():
    """Test 9: Missing debit_credit defaults safely to 'Dr'."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["Bank"],
        "amount": [100.0],
        "debit_credit": [None],
    })

    res = handle_missing_values(df)

    assert len(res) == 1
    assert res.iloc[0]["debit_credit"] == "Dr"


def test_handle_missing_values_preserves_zero_amounts():
    """Test 10: Explicit zero amount (0.0) is preserved as a valid transaction."""
    df = pd.DataFrame({
        "transaction_id": ["T1"],
        "entry_date": pd.to_datetime(["2025-04-01"]),
        "account_head": ["Discount Allowed"],
        "amount": [0.0],
        "debit_credit": ["Dr"],
    })

    res = handle_missing_values(df)

    assert len(res) == 1
    assert res.iloc[0]["amount"] == 0.0


def test_handle_missing_values_preserves_dtypes():
    """Test 11: Data types remain strictly intact (float64, datetime64)."""
    df = _create_sample_df()
    res = handle_missing_values(df)

    assert pd.api.types.is_float_dtype(res["amount"])
    assert pd.api.types.is_datetime64_any_dtype(res["entry_date"])


def test_handle_missing_values_preserves_row_order():
    """Test 12: Surviving rows maintain their original relative order."""
    df = _create_sample_df()
    df.loc[1, "amount"] = np.nan  # Drop middle row

    res = handle_missing_values(df)

    assert len(res) == 2
    assert res.iloc[0]["transaction_id"] == "TX001"
    assert res.iloc[1]["transaction_id"] == "TX003"


def test_handle_missing_values_non_mutation():
    """Test 13: Input DataFrame is completely unmodified."""
    df = _create_sample_df()
    cols_before = list(df.columns)
    shape_before = df.shape
    values_before = df.copy(deep=True)

    handle_missing_values(df)

    assert list(df.columns) == cols_before
    assert df.shape == shape_before
    pd.testing.assert_frame_equal(df, values_before)


def test_handle_missing_values_idempotence():
    """Test 14: Calling function multiple times yields identical results."""
    df = _create_sample_df()
    res1 = handle_missing_values(df)
    res2 = handle_missing_values(res1)

    pd.testing.assert_frame_equal(res1, res2)


def test_handle_missing_values_empty_dataframe():
    """Test 15: Empty DataFrame returns empty DataFrame cleanly."""
    df = pd.DataFrame()
    res = handle_missing_values(df)
    assert res.empty


def test_handle_missing_values_all_rows_dropped():
    """Test 16: If all rows are missing critical fields, returns empty DataFrame with same columns."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
        "account_head": ["Bank", "Sales"],
        "amount": [np.nan, np.nan],
    })

    res = handle_missing_values(df)
    assert res.empty
    assert list(res.columns) == ["transaction_id", "entry_date", "account_head", "amount"]


def test_handle_missing_values_invalid_input_type():
    """Test 17: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        handle_missing_values("not a dataframe")


def test_integration_pipeline_csv(tmp_path: Path):
    """Test 18: Full pipeline CSV through handle_missing_values."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'T1,01/04/2025,Bank,ABC,"₹10,000",Dr\n'
        'T2,02/04/2025,Sales,,,"Cr"\n'  # Missing amount -> should be dropped
        'T3,03/04/2025,Rent,,"₹5,000",Dr\n',  # Missing party -> becomes "Unknown"
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    report = generate_ingestion_report(df_norm)
    assert report["total_rows"] == 3

    df_clean = handle_missing_values(df_norm)

    assert len(df_clean) == 2
    assert list(df_clean["transaction_id"]) == ["T1", "T3"]
    assert df_clean.iloc[1]["counterparty_name"] == "Unknown"


def test_integration_pipeline_excel(tmp_path: Path):
    """Test 19: Full pipeline Excel through handle_missing_values."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1", "E2"],
        "Date": ["2025-05-01", "2025-05-02"],
        "Account": ["Vendor A", "Vendor B"],
        "Amount": ["15,000", "25,000"],
        "Dr/Cr": ["Dr", "Dr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    report = generate_ingestion_report(df_norm)
    assert report["total_rows"] == 2

    df_clean = handle_missing_values(df_norm)

    assert len(df_clean) == 2
    assert list(df_clean["transaction_id"]) == ["E1", "E2"]


def test_integration_pipeline_tally(tmp_path: Path):
    """Test 20: Full pipeline Tally XML through handle_missing_values."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250401</DATE>"
        "<VOUCHERNUMBER>V100</VOUCHERNUMBER>"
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
    report = generate_ingestion_report(df_norm)
    assert report["total_rows"] == 1

    df_clean = handle_missing_values(df_norm)

    assert len(df_clean) == 1
    assert df_clean.iloc[0]["transaction_id"] == "V100"
    assert df_clean.iloc[0]["amount"] == 25000.0

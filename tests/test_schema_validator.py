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
    REQUIRED_CANONICAL_COLUMNS,
)


def _create_valid_canonical_df() -> pd.DataFrame:
    """Helper to create a structurally valid normalized DataFrame."""
    return pd.DataFrame({
        "transaction_id": ["TX001", "TX002"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
        "account_head": ["BANK ACCOUNT", "SALES ACCOUNT"],
        "amount": [25000.0, 50000.0],
        "debit_credit": ["Dr", "Cr"],
        "counterparty_name": ["ABC LTD", "XYZ CORP"],
        "currency": ["INR", "INR"],
    })


def test_validate_schema_fully_valid():
    """Test 1: Structurally sound DataFrame passes validation with empty error list."""
    df = _create_valid_canonical_df()
    is_valid, errors = validate_schema(df)
    assert is_valid is True
    assert errors == []


def test_validate_schema_missing_one_required_column():
    """Test 2: Missing one required column fails validation with informative error."""
    df = _create_valid_canonical_df().drop(columns=["amount"])
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert len(errors) == 1
    assert "Missing required column: 'amount'" in errors[0]


def test_validate_schema_missing_multiple_required_columns():
    """Test 3: Missing multiple required columns reports all missing columns."""
    df = _create_valid_canonical_df().drop(columns=["amount", "transaction_id"])
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert len(errors) == 2
    assert any("transaction_id" in err for err in errors)
    assert any("amount" in err for err in errors)


def test_validate_schema_optional_columns_absent():
    """Test 4: Absence of optional columns (counterparty, narration, etc.) still passes."""
    df = _create_valid_canonical_df()[REQUIRED_CANONICAL_COLUMNS]
    is_valid, errors = validate_schema(df)
    assert is_valid is True
    assert errors == []


def test_validate_schema_empty_no_columns():
    """Test 5: Completely empty DataFrame fails with actionable diagnostic error."""
    df = pd.DataFrame()
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert "completely empty" in errors[0]


def test_validate_schema_empty_with_columns():
    """Test 6: Empty DataFrame with columns but 0 rows fails validation."""
    df = pd.DataFrame(columns=REQUIRED_CANONICAL_COLUMNS)
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert "0 records" in errors[0]


def test_validate_schema_invalid_input_type():
    """Test 7: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        validate_schema("not a dataframe")


def test_validate_schema_extra_columns_allowed():
    """Test 8: Extra unmapped columns are permitted and do not cause failure."""
    df = _create_valid_canonical_df()
    df["cost_center"] = ["CC1", "CC2"]
    df["internal_audit_flag"] = [True, False]
    is_valid, errors = validate_schema(df)
    assert is_valid is True
    assert errors == []


def test_validate_schema_column_ordering_independent():
    """Test 9: Permuted column order has no effect on validation validity."""
    df = _create_valid_canonical_df()
    shuffled_cols = ["amount", "account_head", "transaction_id", "debit_credit", "entry_date"]
    df_shuffled = df[shuffled_cols]
    is_valid, errors = validate_schema(df_shuffled)
    assert is_valid is True
    assert errors == []


def test_validate_schema_duplicate_columns():
    """Test 10: Duplicate column names are rejected."""
    df = pd.DataFrame([[1, 2]], columns=["amount", "amount"])
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert "Duplicate column names detected" in errors[0]


def test_validate_schema_invalid_amount_dtype():
    """Test 11: Non-numeric amount column fails validation."""
    df = _create_valid_canonical_df()
    df["amount"] = ["25000", "50000"]  # String object dtype
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert any("non-numeric" in err for err in errors)


def test_validate_schema_invalid_date_dtype():
    """Test 12: Non-datetime entry_date column fails validation."""
    df = _create_valid_canonical_df()
    df["entry_date"] = ["2025-04-01", "2025-04-02"]  # String object dtype
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert any("invalid dtype" in err for err in errors)


def test_validate_schema_invalid_debit_credit_values():
    """Test 13: Debit/credit values other than 'Dr' or 'Cr' fail validation."""
    df = _create_valid_canonical_df()
    df["debit_credit"] = ["Dr", "Unknown"]
    is_valid, errors = validate_schema(df)
    assert is_valid is False
    assert any("invalid directional values" in err for err in errors)


def test_validate_schema_optional_fields_with_nulls():
    """Test 14: Nulls in optional columns do not cause schema validation failure."""
    df = _create_valid_canonical_df()
    df["counterparty_name"] = [None, np.nan]
    is_valid, errors = validate_schema(df)
    assert is_valid is True
    assert errors == []


def test_validate_schema_does_not_mutate_input():
    """Test 15: validate_schema is purely observational and does not mutate the DataFrame."""
    df = _create_valid_canonical_df()
    cols_before = list(df.columns)
    dtypes_before = list(df.dtypes)
    shape_before = df.shape

    validate_schema(df)

    assert list(df.columns) == cols_before
    assert list(df.dtypes) == dtypes_before
    assert df.shape == shape_before


def test_integration_full_pipeline_csv(tmp_path: Path):
    """Test 16: Complete ingestion pipeline from CSV through validation gate."""
    file_path = tmp_path / "journal.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'J01,01/04/2025,"office supplies a/c.","stationery mart pvt. ltd.","₹15,000",Dr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    is_valid, errors = validate_schema(df_norm)

    assert is_valid is True
    assert errors == []


def test_integration_full_pipeline_excel(tmp_path: Path):
    """Test 17: Complete ingestion pipeline from Excel through validation gate."""
    file_path = tmp_path / "journal.xlsx"
    pd.DataFrame({
        "Transaction ID": ["EX001"],
        "Date": ["2025-04-01"],
        "Account": ["Consulting Revenue"],
        "Amount": ["50,000"],
        "Dr/Cr": ["Cr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    is_valid, errors = validate_schema(df_norm)

    assert is_valid is True
    assert errors == []


def test_integration_full_pipeline_tally(tmp_path: Path):
    """Test 18: Complete ingestion pipeline from Tally XML through validation gate."""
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
    is_valid, errors = validate_schema(df_norm)

    assert is_valid is True
    assert errors == []

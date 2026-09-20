import json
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
)


def _create_sample_df() -> pd.DataFrame:
    """Helper to create a standard sample DataFrame."""
    return pd.DataFrame({
        "transaction_id": ["TX001", "TX002", "TX003"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-15", "2025-04-30"]),
        "account_head": ["BANK ACCOUNT", "SALES ACCOUNT", "RENT EXPENSE"],
        "amount": [10000.0, 25000.0, 5000.0],
        "debit_credit": ["Dr", "Cr", "Dr"],
        "counterparty_name": ["ABC LTD", "XYZ CORP", None],
        "source_file": ["ledger_q1.xlsx", "ledger_q1.xlsx", "ledger_q1.xlsx"],
    })


def test_generate_ingestion_report_fully_populated():
    """Test 1: Normal report contains accurate dimensions, dates, and zero error metrics."""
    df = _create_sample_df()
    report = generate_ingestion_report(df)

    assert report["total_rows"] == 3
    assert report["total_columns"] == 7
    assert report["date_range"] == {"min": "2025-04-01", "max": "2025-04-30"}
    assert report["missing_values"]["counterparty_name"] == 1
    assert report["missing_values"]["amount"] == 0
    assert report["duplicate_transaction_ids"]["count"] == 0
    assert report["duplicate_transaction_ids"]["unique_duplicate_ids"] == []
    assert report["invalid_records"]["count"] == 0
    assert report["source_information"]["source_files"] == ["ledger_q1.xlsx"]


def test_generate_ingestion_report_missing_values():
    """Test 2: Accurately counts missing values across columns."""
    df = _create_sample_df()
    df.loc[0, "amount"] = np.nan
    df.loc[1, "entry_date"] = pd.NaT

    report = generate_ingestion_report(df)

    assert report["missing_values"]["amount"] == 1
    assert report["missing_values"]["entry_date"] == 1
    assert report["missing_values"]["transaction_id"] == 0


def test_generate_ingestion_report_date_range():
    """Test 3: Date range extracts minimum and maximum calendar dates."""
    df = pd.DataFrame({
        "entry_date": pd.to_datetime(["2025-05-10", "2025-01-01", "2025-12-31"]),
    })

    report = generate_ingestion_report(df)

    assert report["date_range"]["min"] == "2025-01-01"
    assert report["date_range"]["max"] == "2025-12-31"


def test_generate_ingestion_report_all_missing_dates():
    """Test 4: When all dates are NaT, date_range evaluates to None without crashing."""
    df = pd.DataFrame({
        "entry_date": [pd.NaT, pd.NaT],
    })

    report = generate_ingestion_report(df)

    assert report["date_range"] == {"min": None, "max": None}


def test_generate_ingestion_report_duplicate_transaction_ids():
    """Test 5: Identifies duplicate transaction IDs and affected row counts."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX002", "TX002", "TX003", "TX003", "TX003"],
        "amount": [100, 200, 200, 300, 300, 300],
    })

    report = generate_ingestion_report(df)

    dupe_info = report["duplicate_transaction_ids"]
    assert dupe_info["unique_duplicate_ids"] == ["TX002", "TX003"]
    assert dupe_info["unique_duplicate_id_count"] == 2
    assert dupe_info["count"] == 5  # 2 for TX002 + 3 for TX003


def test_generate_ingestion_report_no_duplicate_ids():
    """Test 6: Unique transaction IDs report 0 duplicate count and empty list."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX002", "TX003"],
    })

    report = generate_ingestion_report(df)

    assert report["duplicate_transaction_ids"]["count"] == 0
    assert report["duplicate_transaction_ids"]["unique_duplicate_ids"] == []


def test_generate_ingestion_report_invalid_records_isolation():
    """Test 7: Counts rows with missing core fields without double-counting multi-field errors."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "entry_date": [pd.Timestamp("2025-04-01"), pd.NaT, pd.Timestamp("2025-04-03")],
        "account_head": ["Bank", None, "Sales"],
        "amount": [1000.0, np.nan, 3000.0],
        "debit_credit": ["Dr", "Cr", "Cr"],
    })

    report = generate_ingestion_report(df)

    # Row index 1 (T2) has 3 issues: entry_date, account_head, amount missing.
    # It must count as 1 invalid record. Total invalid rows = 1.
    assert report["invalid_records"]["count"] == 1
    assert report["invalid_records"]["details"]["missing_amount"] == 1
    assert report["invalid_records"]["details"]["missing_entry_date"] == 1
    assert report["invalid_records"]["details"]["missing_account_head"] == 1


def test_generate_ingestion_report_multiple_source_files():
    """Test 8: Extracts deterministic sorted list of source files."""
    df = pd.DataFrame({
        "source_file": ["march.csv", "jan.csv", "feb.csv", "jan.csv"],
    })

    report = generate_ingestion_report(df)

    assert report["source_information"]["source_files"] == ["feb.csv", "jan.csv", "march.csv"]
    assert report["source_information"]["total_source_files"] == 3


def test_generate_ingestion_report_missing_source_file_column():
    """Test 9: Missing source_file column safely returns empty list."""
    df = pd.DataFrame({"amount": [100]})
    report = generate_ingestion_report(df)

    assert report["source_information"] == {"source_files": [], "total_source_files": 0}


def test_generate_ingestion_report_extra_columns():
    """Test 10: Extra unmapped columns are counted in total_columns and missing_values."""
    df = pd.DataFrame({
        "amount": [100, 200],
        "cost_center": ["North", None],
    })

    report = generate_ingestion_report(df)

    assert report["total_columns"] == 2
    assert report["missing_values"]["cost_center"] == 1


def test_generate_ingestion_report_empty_dataframe_no_columns():
    """Test 11: Completely empty DataFrame (0x0) returns clean zero-valued report."""
    df = pd.DataFrame()
    report = generate_ingestion_report(df)

    assert report["total_rows"] == 0
    assert report["total_columns"] == 0
    assert report["date_range"] == {"min": None, "max": None}
    assert report["missing_values"] == {}
    assert report["duplicate_transaction_ids"]["count"] == 0
    assert report["invalid_records"]["count"] == 0


def test_generate_ingestion_report_empty_dataframe_with_columns():
    """Test 12: Empty DataFrame with columns (0xN) returns clean zero-valued report."""
    df = pd.DataFrame(columns=["transaction_id", "amount"])
    report = generate_ingestion_report(df)

    assert report["total_rows"] == 0
    assert report["total_columns"] == 2
    assert report["missing_values"] == {"transaction_id": 0, "amount": 0}


def test_generate_ingestion_report_invalid_input_type():
    """Test 13: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        generate_ingestion_report("not a dataframe")


def test_generate_ingestion_report_non_mutation():
    """Test 14: Input DataFrame is completely unmodified."""
    df = _create_sample_df()
    cols_before = list(df.columns)
    shape_before = df.shape

    generate_ingestion_report(df)

    assert list(df.columns) == cols_before
    assert df.shape == shape_before


def test_generate_ingestion_report_json_serializable():
    """Test 15: Output report serializes cleanly to JSON for FastAPI."""
    df = _create_sample_df()
    report = generate_ingestion_report(df)

    json_str = json.dumps(report)
    deserialized = json.loads(json_str)

    assert deserialized["total_rows"] == 3
    assert deserialized["date_range"]["min"] == "2025-04-01"


def test_integration_pipeline_csv_report(tmp_path: Path):
    """Test 16: Complete ingestion pipeline from CSV through ingestion report."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Amount,Dr/Cr\n'
        'T1,01/04/2025,Bank,"₹10,000",Dr\n'
        'T2,15/04/2025,Sales,"₹20,000",Cr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    is_valid, errors = validate_schema(df_norm)
    assert is_valid is True

    report = generate_ingestion_report(df_norm)

    assert report["total_rows"] == 2
    assert report["date_range"]["min"] == "2025-04-01"
    assert report["date_range"]["max"] == "2025-04-15"
    assert report["invalid_records"]["count"] == 0


def test_integration_pipeline_excel_report(tmp_path: Path):
    """Test 17: Complete ingestion pipeline from Excel through ingestion report."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1", "E2"],
        "Date": ["2025-05-01", "2025-05-31"],
        "Account": ["Vendor", "Vendor"],
        "Amount": ["15,000", "25,000"],
        "Dr/Cr": ["Dr", "Dr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    is_valid, errors = validate_schema(df_norm)
    assert is_valid is True

    report = generate_ingestion_report(df_norm)

    assert report["total_rows"] == 2
    assert report["date_range"]["min"] == "2025-05-01"
    assert report["date_range"]["max"] == "2025-05-31"


def test_integration_pipeline_tally_report(tmp_path: Path):
    """Test 18: Complete ingestion pipeline from Tally XML through ingestion report."""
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

    report = generate_ingestion_report(df_norm)

    assert report["total_rows"] == 1
    assert report["date_range"]["min"] == "2025-04-01"
    assert report["invalid_records"]["count"] == 0

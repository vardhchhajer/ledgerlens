from datetime import date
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
)


def test_standardize_dates_iso_strings():
    """Test 1: ISO formatted strings standardize to normalized midnight timestamps."""
    df = pd.DataFrame({
        "entry_date": ["2025-04-01", "2025/04/02", "2025-12-31"],
        "amount": [100, 200, 300],
    })

    res = standardize_dates(df)

    assert pd.api.types.is_datetime64_any_dtype(res["entry_date"])
    assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01 00:00:00")
    assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-04-02 00:00:00")
    assert res.iloc[2]["entry_date"] == pd.Timestamp("2025-12-31 00:00:00")


def test_standardize_dates_tally_format():
    """Test 2: Tally compact YYYYMMDD strings and integers parse correctly."""
    df = pd.DataFrame({
        "entry_date": ["20250401", 20250402],
    })

    res = standardize_dates(df)

    assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")
    assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-04-02")


def test_standardize_dates_indian_day_first():
    """Test 3: DD-MM-YYYY and DD/MM/YYYY parse with day-first convention."""
    df = pd.DataFrame({
        "entry_date": ["01/04/2025", "25-04-2025"],
    })

    res = standardize_dates(df)

    assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")  # April 1st, not Jan 4th
    assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-04-25")


def test_standardize_dates_ambiguous_day_first():
    """Test 4: Ambiguous dates like 05/06/2025 deterministically parse as 5 June 2025."""
    df = pd.DataFrame({
        "entry_date": ["05/06/2025"],
    })

    res = standardize_dates(df)

    assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-06-05")


def test_standardize_dates_named_month():
    """Test 5: Dates containing textual month names parse accurately."""
    df = pd.DataFrame({
        "entry_date": ["01-Apr-2025", "15 August 2025"],
    })

    res = standardize_dates(df)

    assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")
    assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-08-15")


def test_standardize_dates_excel_timestamp_and_date_objects():
    """Test 6: Native Excel timestamps and date objects normalize to midnight."""
    df = pd.DataFrame({
        "entry_date": [
            pd.Timestamp("2025-04-01 14:30:00"),
            date(2025, 4, 2),
        ],
    })

    res = standardize_dates(df)

    assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01 00:00:00")
    assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-04-02 00:00:00")


def test_standardize_dates_missing_values():
    """Test 7: None, empty strings, and NaN are converted to pd.NaT without inventing dates."""
    df = pd.DataFrame({
        "entry_date": [None, "", np.nan, "   "],
    })

    res = standardize_dates(df)

    assert pd.isna(res.iloc[0]["entry_date"])
    assert pd.isna(res.iloc[1]["entry_date"])
    assert pd.isna(res.iloc[2]["entry_date"])
    assert pd.isna(res.iloc[3]["entry_date"])


def test_standardize_dates_invalid_dates():
    """Test 8: Impossible calendar dates (Feb 31) and corrupt strings coerce to NaT."""
    df = pd.DataFrame({
        "entry_date": ["31/02/2025", "2025-13-45", "not-a-date"],
    })

    res = standardize_dates(df)

    assert pd.isna(res.iloc[0]["entry_date"])
    assert pd.isna(res.iloc[1]["entry_date"])
    assert pd.isna(res.iloc[2]["entry_date"])


def test_standardize_dates_missing_column():
    """Test 9: Missing entry_date column raises ValueError."""
    df = pd.DataFrame({"amount": [100]})
    with pytest.raises(ValueError, match="missing required column: 'entry_date'"):
        standardize_dates(df)


def test_standardize_dates_empty_dataframe():
    """Test 10: Empty DataFrame with entry_date column returns empty DataFrame."""
    df = pd.DataFrame(columns=["entry_date", "amount"])
    res = standardize_dates(df)
    assert res.empty
    assert pd.api.types.is_datetime64_any_dtype(res["entry_date"])


def test_standardize_dates_preserves_unrelated_columns_and_order():
    """Test 11: Unrelated columns, values, types, and row order are strictly preserved."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX002"],
        "entry_date": ["2025-04-01", "2025-04-02"],
        "account_head": ["Bank", "Sales"],
        "amount": ["₹10,000", "₹20,000"],
        "narration": ["Note 1", "Note 2"],
    })

    res = standardize_dates(df)

    assert list(res["transaction_id"]) == ["TX001", "TX002"]
    assert list(res["account_head"]) == ["Bank", "Sales"]
    assert list(res["amount"]) == ["₹10,000", "₹20,000"]  # Untouched
    assert list(res["narration"]) == ["Note 1", "Note 2"]


def test_standardize_dates_vectorized_dt_accessors():
    """Test 12: Standardized dates natively support pandas .dt accessors for ML features."""
    df = pd.DataFrame({
        "entry_date": ["2025-04-01", "2025-04-05", "2025-04-30"],
    })

    res = standardize_dates(df)

    years = res["entry_date"].dt.year.tolist()
    months = res["entry_date"].dt.month.tolist()
    days = res["entry_date"].dt.day.tolist()
    day_of_week = res["entry_date"].dt.dayofweek.tolist()
    is_month_end = res["entry_date"].dt.is_month_end.tolist()

    assert years == [2025, 2025, 2025]
    assert months == [4, 4, 4]
    assert days == [1, 5, 30]
    assert day_of_week == [1, 5, 2]  # Tuesday, Saturday, Wednesday
    assert is_month_end == [False, False, True]


def test_integration_csv_pipeline(tmp_path: Path):
    """Test 13: End-to-end integration: CSV -> load_csv -> map_columns_to_schema -> standardize_dates."""
    file_path = tmp_path / "test.csv"
    file_path.write_text(
        "Txn ID,Posting Date,Ledger,Amount\n"
        "T001,01/04/2025,Cash,1000\n",
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_std = standardize_dates(df_mapped)

    assert df_std.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")


def test_integration_excel_pipeline(tmp_path: Path):
    """Test 14: End-to-end integration: Excel -> load_excel -> map_columns_to_schema -> standardize_dates."""
    file_path = tmp_path / "test.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E001"],
        "Date": [date(2025, 4, 1)],
        "Account": ["Bank"],
        "Amount": [5000],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_std = standardize_dates(df_mapped)

    assert df_std.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")


def test_integration_tally_pipeline(tmp_path: Path):
    """Test 15: End-to-end integration: Tally XML -> parse_tally_xml -> map_columns_to_schema -> standardize_dates."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250401</DATE>"
        "<VOUCHERNUMBER>V001</VOUCHERNUMBER>"
        "<ALLLEDGERENTRIES.LIST>"
        "<LEDGERNAME>Rent</LEDGERNAME>"
        "<AMOUNT>-25000</AMOUNT>"
        "<ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>"
        "</ALLLEDGERENTRIES.LIST>"
        "</VOUCHER></BODY></ENVELOPE>",
        encoding="utf-8"
    )

    df_raw = parse_tally_xml(file_path)
    df_mapped = map_columns_to_schema(df_raw, "tally_xml")
    df_std = standardize_dates(df_mapped)

    assert df_std.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")

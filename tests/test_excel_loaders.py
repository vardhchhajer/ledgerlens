from datetime import date
from pathlib import Path
import pandas as pd
import pytest

from backend.app.ingestion.loaders import load_excel


def test_load_excel_normal(tmp_path: Path):
    """Test 1: Normal workbook loads rows and columns accurately."""
    file_path = tmp_path / "transactions.xlsx"
    df_in = pd.DataFrame(
        {
            "Txn ID": ["T001", "T002", "T003"],
            "Date": ["01-04-2025", "02-04-2025", "03-04-2025"],
            "Ledger": ["Bank", "Purchase", "Sales"],
            "Party": ["ABC Ltd", "XYZ Ltd", "DEF Ltd"],
            "Amount": [10000, 25000, 30000],
            "Dr/Cr": ["Dr", "Dr", "Cr"],
        }
    )
    df_in.to_excel(file_path, sheet_name="Transactions", index=False)

    df_out = load_excel(file_path)

    assert isinstance(df_out, pd.DataFrame)
    assert df_out.shape == (3, 6)
    assert list(df_out.columns) == [
        "Txn ID",
        "Date",
        "Ledger",
        "Party",
        "Amount",
        "Dr/Cr",
    ]
    assert df_out.iloc[0]["Txn ID"] == "T001"
    assert df_out.iloc[1]["Amount"] == 25000


def test_load_excel_multi_sheet(tmp_path: Path):
    """Test 2: Multi-sheet workbook deterministically loads the first worksheet."""
    file_path = tmp_path / "multi_sheet.xlsx"
    df_transactions = pd.DataFrame(
        {
            "Txn ID": ["T001", "T002"],
            "Account": ["Bank", "Sales"],
            "Amount": [10000, 20000],
        }
    )
    df_notes = pd.DataFrame(
        {
            "Notes": ["Audit sample file", "Do not modify"],
        }
    )

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        df_transactions.to_excel(writer, sheet_name="Transactions", index=False)
        df_notes.to_excel(writer, sheet_name="Notes", index=False)

    df_out = load_excel(file_path)

    assert df_out.shape == (2, 3)
    assert list(df_out.columns) == ["Txn ID", "Account", "Amount"]
    assert df_out.iloc[0]["Account"] == "Bank"


def test_load_excel_empty_sheet_with_headers(tmp_path: Path):
    """Test 3: Sheet with headers but 0 records returns an empty DataFrame with columns."""
    file_path = tmp_path / "empty_with_headers.xlsx"
    df_in = pd.DataFrame(columns=["Txn ID", "Date", "Account", "Amount"])
    df_in.to_excel(file_path, sheet_name="Transactions", index=False)

    df_out = load_excel(file_path)

    assert isinstance(df_out, pd.DataFrame)
    assert df_out.shape == (0, 4)
    assert list(df_out.columns) == ["Txn ID", "Date", "Account", "Amount"]


def test_load_excel_completely_blank_sheet(tmp_path: Path):
    """Test 4: Completely blank worksheet (0 cols, 0 rows) raises ValueError."""
    file_path = tmp_path / "blank_sheet.xlsx"
    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        pd.DataFrame().to_excel(writer, sheet_name="Blank", index=False)

    with pytest.raises(ValueError, match="Excel sheet contains no data"):
        load_excel(file_path)


def test_load_excel_missing_file():
    """Test 5: Non-existent file path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Excel file not found"):
        load_excel("missing_workbook_9999.xlsx")


def test_load_excel_directory_path(tmp_path: Path):
    """Test 6: Providing a directory path instead of a file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Excel file not found"):
        load_excel(tmp_path)


def test_load_excel_special_characters(tmp_path: Path):
    """Test 7: Special characters (₹, &, accented text) load without corruption."""
    file_path = tmp_path / "special_chars.xlsx"
    df_in = pd.DataFrame(
        {
            "Voucher No": ["V001"],
            "Account": ["ABC & Sons"],
            "Amount": ["₹25,000"],
            "Narration": ["Payment for München Traders - chairs, tables"],
        }
    )
    df_in.to_excel(file_path, index=False)

    df_out = load_excel(file_path)

    assert df_out.shape == (1, 4)
    assert df_out.iloc[0]["Account"] == "ABC & Sons"
    assert df_out.iloc[0]["Amount"] == "₹25,000"
    assert "München" in df_out.iloc[0]["Narration"]


def test_load_excel_dates_and_numerics(tmp_path: Path):
    """Test 8: Native date cells and numeric types are preserved."""
    file_path = tmp_path / "dates_numerics.xlsx"
    df_in = pd.DataFrame(
        {
            "Date": [date(2025, 4, 1), date(2025, 4, 2)],
            "Amount": [10000, 25000.50],
        }
    )
    df_in.to_excel(file_path, index=False)

    df_out = load_excel(file_path)

    assert df_out.shape == (2, 2)
    assert df_out.iloc[0]["Amount"] == 10000
    assert df_out.iloc[1]["Amount"] == 25000.50
    # Date should be preserved as datetime-like or date
    assert pd.to_datetime(df_out.iloc[0]["Date"]).strftime("%Y-%m-%d") == "2025-04-01"


def test_load_excel_corrupted_file(tmp_path: Path):
    """Test 9: Corrupted or 0-byte file raises ValueError."""
    corrupted_path = tmp_path / "corrupted.xlsx"
    corrupted_path.write_bytes(b"not a valid zip file or excel workbook")

    with pytest.raises(ValueError, match="Invalid or corrupted Excel file"):
        load_excel(corrupted_path)


def test_load_excel_accepts_str_and_path(tmp_path: Path):
    """Test 10: Accepts both str and Path instances interchangeably."""
    file_path = tmp_path / "path_test.xlsx"
    pd.DataFrame({"A": [1]}).to_excel(file_path, index=False)

    df_path = load_excel(file_path)
    df_str = load_excel(str(file_path))

    pd.testing.assert_frame_equal(df_path, df_str)

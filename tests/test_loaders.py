from pathlib import Path
import pandas as pd
import pytest

from backend.app.ingestion.loaders import load_csv


def test_load_csv_normal(tmp_path: Path):
    """Test A: Normal CSV loads correctly with expected shape and columns."""
    content = (
        "Transaction ID,Date,Account,Amount\n"
        "TX001,2025-01-01,Bank,10000\n"
        "TX002,2025-01-02,Sales,20000\n"
    )
    file_path = tmp_path / "normal.csv"
    file_path.write_text(content, encoding="utf-8")

    df = load_csv(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 4)
    assert list(df.columns) == ["Transaction ID", "Date", "Account", "Amount"]
    assert df.iloc[0]["Transaction ID"] == "TX001"
    assert df.iloc[1]["Amount"] == 20000


def test_load_csv_empty_with_headers(tmp_path: Path):
    """Test B: CSV with headers but zero records returns 0-row DataFrame."""
    content = "Transaction ID,Date,Account,Amount\n"
    file_path = tmp_path / "empty_with_headers.csv"
    file_path.write_text(content, encoding="utf-8")

    df = load_csv(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (0, 4)
    assert list(df.columns) == ["Transaction ID", "Date", "Account", "Amount"]


def test_load_csv_missing_file():
    """Test C: Non-existent file path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        load_csv("non_existent_file_path_12345.csv")


def test_load_csv_special_characters_and_bom(tmp_path: Path):
    """Test D: Special characters (₹, accented text, BOM) load without corruption."""
    content = (
        "\ufeffVoucher No,Account,Amount,Narration\n"
        "V001,ABC & Sons,₹25000,Payment for München Traders\n"
    )
    file_path = tmp_path / "special_chars.csv"
    file_path.write_text(content, encoding="utf-8-sig")

    df = load_csv(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 4)
    # BOM must not be prepended to the first column name
    assert list(df.columns) == ["Voucher No", "Account", "Amount", "Narration"]
    assert df.iloc[0]["Account"] == "ABC & Sons"
    assert df.iloc[0]["Amount"] == "₹25000"
    assert "München" in df.iloc[0]["Narration"]


def test_load_csv_quoted_commas(tmp_path: Path):
    """Test E: Quoted fields containing commas are preserved as single columns."""
    content = (
        "Transaction ID,Narration\n"
        'TX001,"Payment for chairs, tables and equipment"\n'
    )
    file_path = tmp_path / "quoted.csv"
    file_path.write_text(content, encoding="utf-8")

    df = load_csv(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 2)
    assert df.iloc[0]["Narration"] == "Payment for chairs, tables and equipment"


def test_load_csv_completely_empty_file(tmp_path: Path):
    """Test F: Completely empty file (0 bytes) raises ValueError."""
    file_path = tmp_path / "zero_bytes.csv"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="CSV file contains no data"):
        load_csv(file_path)


def test_load_csv_accepts_str_and_path(tmp_path: Path):
    """Test G: Function accepts both str and Path instances."""
    file_path = tmp_path / "test.csv"
    file_path.write_text("ID,Value\n1,100\n", encoding="utf-8")

    # Pass as Path object
    df_path = load_csv(file_path)
    # Pass as str
    df_str = load_csv(str(file_path))

    pd.testing.assert_frame_equal(df_path, df_str)


def test_load_csv_directory_path_raises_error(tmp_path: Path):
    """Test H: Providing a directory path instead of a file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        load_csv(tmp_path)


def test_load_csv_malformed_structure(tmp_path: Path):
    """Test I: Malformed CSV structure raises ParserError."""
    # Line 2 has 2 fields, line 3 has 4 fields without quoting
    content = (
        "Col1,Col2\n"
        "A,B\n"
        "C,D,E,F\n"
    )
    file_path = tmp_path / "malformed.csv"
    file_path.write_text(content, encoding="utf-8")

    with pytest.raises(pd.errors.ParserError):
        load_csv(file_path)

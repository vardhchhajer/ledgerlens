from pathlib import Path
import pandas as pd
import pytest

from backend.app.ingestion.loaders import (
    detect_source_format,
    load_csv,
    load_excel,
    parse_tally_xml,
)


def test_detect_source_format_csv(tmp_path: Path):
    """Test 1: Standard CSV file is identified as 'csv'."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text("Date,Amount\n2025-01-01,100\n", encoding="utf-8")

    assert detect_source_format(file_path) == "csv"


def test_detect_source_format_xlsx(tmp_path: Path):
    """Test 2: Standard XLSX file is identified as 'excel'."""
    file_path = tmp_path / "transactions.xlsx"
    pd.DataFrame({"A": [1, 2]}).to_excel(file_path, index=False)

    assert detect_source_format(file_path) == "excel"


def test_detect_source_format_tally_xml(tmp_path: Path):
    """Test 3: Tally XML containing <ENVELOPE> is identified as 'tally_xml'."""
    file_path = tmp_path / "export.xml"
    file_path.write_text("<ENVELOPE><BODY><VOUCHER></VOUCHER></BODY></ENVELOPE>", encoding="utf-8")

    assert detect_source_format(file_path) == "tally_xml"


def test_detect_source_format_uppercase_extensions(tmp_path: Path):
    """Test 4: Case-insensitive extension recognition."""
    csv_file = tmp_path / "DATA.CSV"
    csv_file.write_text("ID,Val\n1,10\n", encoding="utf-8")

    xlsx_file = tmp_path / "DATA.XLSX"
    pd.DataFrame({"A": [1]}).to_excel(xlsx_file, index=False)

    xml_file = tmp_path / "DATA.XML"
    xml_file.write_text("<ENVELOPE><VOUCHER/></ENVELOPE>", encoding="utf-8")

    assert detect_source_format(csv_file) == "csv"
    assert detect_source_format(xlsx_file) == "excel"
    assert detect_source_format(xml_file) == "tally_xml"


def test_detect_source_format_multiple_dots(tmp_path: Path):
    """Test 5: Filenames with multiple dots use the terminal extension."""
    file_path = tmp_path / "client.audit.q4.2025.transactions.csv"
    file_path.write_text("ID,Amount\n1,500\n", encoding="utf-8")

    assert detect_source_format(file_path) == "csv"


def test_detect_source_format_non_tally_xml(tmp_path: Path):
    """Test 6: Generic XML lacking Tally markers is rejected with ValueError."""
    file_path = tmp_path / "catalog.xml"
    file_path.write_text("<catalog><book id='1'><title>Audit</title></book></catalog>", encoding="utf-8")

    with pytest.raises(ValueError, match="not a recognized Tally XML export"):
        detect_source_format(file_path)


def test_detect_source_format_unsupported_extension(tmp_path: Path):
    """Test 7: JSON exports are detected while unknown extensions are rejected."""
    file_path = tmp_path / "data.json"
    file_path.write_text('{"records": []}', encoding="utf-8")

    assert detect_source_format(file_path) == "json"

    unsupported = tmp_path / "data.parquet"
    unsupported.write_bytes(b"not a parquet file")
    with pytest.raises(ValueError, match="Unsupported file format: '.parquet'"):
        detect_source_format(unsupported)


def test_detect_source_format_no_extension(tmp_path: Path):
    """Test 8: Files lacking an extension raise ValueError."""
    file_path = tmp_path / "ledger_no_ext"
    file_path.write_text("plain text", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        detect_source_format(file_path)


def test_detect_source_format_missing_file():
    """Test 9: Non-existent file path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="File not found"):
        detect_source_format("non_existent_file_9999.csv")


def test_detect_source_format_directory_path(tmp_path: Path):
    """Test 10: Providing a directory path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="File not found"):
        detect_source_format(tmp_path)


def test_detect_source_format_accepts_str_and_path(tmp_path: Path):
    """Test 11: Accepts both str and Path instances interchangeably."""
    file_path = tmp_path / "test.csv"
    file_path.write_text("A\n1\n", encoding="utf-8")

    assert detect_source_format(file_path) == "csv"
    assert detect_source_format(str(file_path)) == "csv"


def test_integration_routing_csv(tmp_path: Path):
    """Test 12: End-to-end routing for CSV -> load_csv -> DataFrame."""
    file_path = tmp_path / "route_test.csv"
    file_path.write_text("TxnID,Amount\nT1,100\nT2,200\n", encoding="utf-8")

    fmt = detect_source_format(file_path)
    assert fmt == "csv"

    # Router dispatch
    loaders = {
        "csv": load_csv,
        "excel": load_excel,
        "tally_xml": parse_tally_xml,
    }
    df = loaders[fmt](file_path)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)


def test_integration_routing_excel(tmp_path: Path):
    """Test 13: End-to-end routing for Excel -> load_excel -> DataFrame."""
    file_path = tmp_path / "route_test.xlsx"
    pd.DataFrame({"TxnID": ["E1"], "Amount": [5000]}).to_excel(file_path, index=False)

    fmt = detect_source_format(file_path)
    assert fmt == "excel"

    loaders = {
        "csv": load_csv,
        "excel": load_excel,
        "tally_xml": parse_tally_xml,
    }
    df = loaders[fmt](file_path)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 2)


def test_integration_routing_tally_xml(tmp_path: Path):
    """Test 14: End-to-end routing for Tally XML -> parse_tally_xml -> DataFrame."""
    file_path = tmp_path / "route_tally.xml"
    xml_content = """<ENVELOPE><BODY><VOUCHER VCHTYPE="Payment">
        <DATE>20250401</DATE>
        <VOUCHERNUMBER>V1</VOUCHERNUMBER>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Vendor</LEDGERNAME>
            <AMOUNT>-1000</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Bank</LEDGERNAME>
            <AMOUNT>1000</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
    </VOUCHER></BODY></ENVELOPE>"""
    file_path.write_text(xml_content, encoding="utf-8")

    fmt = detect_source_format(file_path)
    assert fmt == "tally_xml"

    loaders = {
        "csv": load_csv,
        "excel": load_excel,
        "tally_xml": parse_tally_xml,
    }
    df = loaders[fmt](file_path)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 9)

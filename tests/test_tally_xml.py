from pathlib import Path
import pandas as pd
import pytest

from backend.app.ingestion.loaders import parse_tally_xml


def test_parse_tally_xml_normal_voucher(tmp_path: Path):
    """Test 1: Standard double-entry voucher produces two balanced ledger rows."""
    xml_content = """<?xml version="1.0" encoding="utf-8"?>
<ENVELOPE>
    <HEADER><TALLYREQUEST>Export Data</TALLYREQUEST></HEADER>
    <BODY>
        <IMPORTDATA>
            <REQUESTDATA>
                <TALLYMESSAGE xmlns:UDF="TallyUDF">
                    <VOUCHER VCHTYPE="Payment" ACTION="Create">
                        <DATE>20250401</DATE>
                        <VOUCHERTYPENAME>Payment</VOUCHERTYPENAME>
                        <VOUCHERNUMBER>V001</VOUCHERNUMBER>
                        <REFERENCE>REF-101</REFERENCE>
                        <PARTYLEDGERNAME>ABC Ltd</PARTYLEDGERNAME>
                        <NARRATION>Payment for office supplies</NARRATION>
                        <ALLLEDGERENTRIES.LIST>
                            <LEDGERNAME>ABC Ltd</LEDGERNAME>
                            <ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>
                            <AMOUNT>-10000.00</AMOUNT>
                        </ALLLEDGERENTRIES.LIST>
                        <ALLLEDGERENTRIES.LIST>
                            <LEDGERNAME>HDFC Bank</LEDGERNAME>
                            <ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>
                            <AMOUNT>10000.00</AMOUNT>
                        </ALLLEDGERENTRIES.LIST>
                    </VOUCHER>
                </TALLYMESSAGE>
            </REQUESTDATA>
        </IMPORTDATA>
    </BODY>
</ENVELOPE>"""
    file_path = tmp_path / "normal_tally.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df = parse_tally_xml(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 9)
    assert list(df.columns) == [
        "voucher_number",
        "date",
        "voucher_type",
        "reference_no",
        "party_name",
        "ledger_name",
        "amount",
        "debit_credit",
        "narration",
    ]

    # Row 1: Debit entry for ABC Ltd
    assert df.iloc[0]["voucher_number"] == "V001"
    assert df.iloc[0]["date"] == "20250401"
    assert df.iloc[0]["voucher_type"] == "Payment"
    assert df.iloc[0]["ledger_name"] == "ABC Ltd"
    assert df.iloc[0]["amount"] == 10000.0
    assert df.iloc[0]["debit_credit"] == "Dr"
    assert df.iloc[0]["narration"] == "Payment for office supplies"

    # Row 2: Credit entry for HDFC Bank
    assert df.iloc[1]["voucher_number"] == "V001"
    assert df.iloc[1]["ledger_name"] == "HDFC Bank"
    assert df.iloc[1]["amount"] == 10000.0
    assert df.iloc[1]["debit_credit"] == "Cr"


def test_parse_tally_xml_multiple_vouchers(tmp_path: Path):
    """Test 2: Multiple vouchers across types are all captured without crosstalk."""
    xml_content = """<ENVELOPE><BODY><IMPORTDATA><REQUESTDATA><TALLYMESSAGE>
        <VOUCHER VCHTYPE="Payment">
            <DATE>20250401</DATE>
            <VOUCHERNUMBER>V001</VOUCHERNUMBER>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Rent Expense</LEDGERNAME>
                <ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>
                <AMOUNT>-25000</AMOUNT>
            </ALLLEDGERENTRIES.LIST>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Bank Account</LEDGERNAME>
                <ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>
                <AMOUNT>25000</AMOUNT>
            </ALLLEDGERENTRIES.LIST>
        </VOUCHER>
        <VOUCHER VCHTYPE="Sales">
            <DATE>20250402</DATE>
            <VOUCHERNUMBER>V002</VOUCHERNUMBER>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Customer XYZ</LEDGERNAME>
                <ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>
                <AMOUNT>-50000</AMOUNT>
            </ALLLEDGERENTRIES.LIST>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Sales Account</LEDGERNAME>
                <ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>
                <AMOUNT>50000</AMOUNT>
            </ALLLEDGERENTRIES.LIST>
        </VOUCHER>
    </TALLYMESSAGE></REQUESTDATA></IMPORTDATA></BODY></ENVELOPE>"""
    file_path = tmp_path / "multi_vouchers.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df = parse_tally_xml(file_path)

    assert df.shape == (4, 9)
    assert list(df["voucher_number"]) == ["V001", "V001", "V002", "V002"]
    assert list(df["ledger_name"]) == [
        "Rent Expense",
        "Bank Account",
        "Customer XYZ",
        "Sales Account",
    ]


def test_parse_tally_xml_split_compound_voucher(tmp_path: Path):
    """Test 3: Compound voucher with 1 Debit and 2 Credits (split allocation)."""
    xml_content = """<ENVELOPE><BODY><VOUCHER VCHTYPE="Journal">
        <DATE>20250403</DATE>
        <VOUCHERNUMBER>J001</VOUCHERNUMBER>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Office Renovation</LEDGERNAME>
            <ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>
            <AMOUNT>-30000</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Bank Account</LEDGERNAME>
            <ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>
            <AMOUNT>20000</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Cash Account</LEDGERNAME>
            <ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>
            <AMOUNT>10000</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
    </VOUCHER></BODY></ENVELOPE>"""
    file_path = tmp_path / "compound.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df = parse_tally_xml(file_path)

    assert df.shape == (3, 9)
    assert list(df["debit_credit"]) == ["Dr", "Cr", "Cr"]
    assert list(df["amount"]) == [30000.0, 20000.0, 10000.0]


def test_parse_tally_xml_missing_optional_fields(tmp_path: Path):
    """Test 4: Missing optional fields (narration, reference, party) do not crash parser."""
    xml_content = """<ENVELOPE><BODY><VOUCHER>
        <DATE>20250404</DATE>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Suspense A/c</LEDGERNAME>
            <AMOUNT>5000</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
    </VOUCHER></BODY></ENVELOPE>"""
    file_path = tmp_path / "missing_fields.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df = parse_tally_xml(file_path)

    assert df.shape == (1, 9)
    assert df.iloc[0]["voucher_number"] == "TALLY-UNNUMBERED-000001"
    assert df.iloc[0]["reference_no"] is None
    assert df.iloc[0]["party_name"] is None
    assert df.iloc[0]["narration"] is None
    assert df.iloc[0]["amount"] == 5000.0


def test_parse_tally_xml_valid_empty_zero_vouchers(tmp_path: Path):
    """Test 5: Valid XML with zero vouchers returns 0-row DataFrame with intact columns."""
    xml_content = """<ENVELOPE><HEADER/><BODY><IMPORTDATA/></BODY></ENVELOPE>"""
    file_path = tmp_path / "zero_vouchers.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df = parse_tally_xml(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (0, 9)
    assert "voucher_number" in df.columns
    assert "amount" in df.columns


def test_parse_tally_xml_completely_empty_file(tmp_path: Path):
    """Test 6: Completely empty (0 bytes) file raises ValueError."""
    file_path = tmp_path / "zero_bytes.xml"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Tally XML file is empty"):
        parse_tally_xml(file_path)


def test_parse_tally_xml_malformed_xml(tmp_path: Path):
    """Test 7: Malformed XML with unclosed tags raises ValueError."""
    file_path = tmp_path / "broken.xml"
    file_path.write_text("<ENVELOPE><VOUCHER><DATE>20250401", encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed or invalid Tally XML file"):
        parse_tally_xml(file_path)


def test_parse_tally_xml_missing_file():
    """Test 8: Non-existent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Tally XML file not found"):
        parse_tally_xml("non_existent_tally_12345.xml")


def test_parse_tally_xml_directory_path(tmp_path: Path):
    """Test 9: Providing a directory path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Tally XML file not found"):
        parse_tally_xml(tmp_path)


def test_parse_tally_xml_accepts_str_and_path(tmp_path: Path):
    """Test 10: Accepts both str and Path instances interchangeably."""
    xml_content = """<ENVELOPE><BODY><VOUCHER>
        <DATE>20250401</DATE>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Cash</LEDGERNAME>
            <AMOUNT>100</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
    </VOUCHER></BODY></ENVELOPE>"""
    file_path = tmp_path / "path_test.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df_path = parse_tally_xml(file_path)
    df_str = parse_tally_xml(str(file_path))

    pd.testing.assert_frame_equal(df_path, df_str)


def test_parse_tally_xml_debit_credit_fallback_by_amount_sign(tmp_path: Path):
    """Test 11: When ISDEEMEDPOSITIVE is absent, negative amounts are Dr, positive are Cr."""
    xml_content = """<ENVELOPE><BODY><VOUCHER>
        <DATE>20250405</DATE>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Electricity Bill</LEDGERNAME>
            <AMOUNT>-4500</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
        <ALLLEDGERENTRIES.LIST>
            <LEDGERNAME>Bank Account</LEDGERNAME>
            <AMOUNT>4500</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
    </VOUCHER></BODY></ENVELOPE>"""
    file_path = tmp_path / "sign_test.xml"
    file_path.write_text(xml_content, encoding="utf-8")

    df = parse_tally_xml(file_path)

    assert df.shape == (2, 9)
    assert df.iloc[0]["debit_credit"] == "Dr"
    assert df.iloc[1]["debit_credit"] == "Cr"
    assert df.iloc[0]["amount"] == 4500.0
    assert df.iloc[1]["amount"] == 4500.0

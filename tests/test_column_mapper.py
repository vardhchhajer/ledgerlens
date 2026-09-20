from pathlib import Path
import pandas as pd
import pytest

from backend.app.ingestion.loaders import (
    load_csv,
    load_excel,
    parse_tally_xml,
    map_columns_to_schema,
)


def test_map_columns_basic_csv():
    """Test 1: Standard CSV column names map directly to canonical names."""
    df_raw = pd.DataFrame({
        "Transaction ID": ["TX001"],
        "Date": ["2025-01-01"],
        "Account": ["Bank"],
        "Party": ["ABC Ltd"],
        "Amount": ["10000"],
        "Dr/Cr": ["Dr"],
        "Narration": ["Payment"],
    })

    df_mapped = map_columns_to_schema(df_raw, "csv")

    expected_cols = [
        "transaction_id",
        "entry_date",
        "account_head",
        "counterparty_name",
        "amount",
        "debit_credit",
        "narration",
    ]
    assert list(df_mapped.columns) == expected_cols
    assert df_mapped.iloc[0]["transaction_id"] == "TX001"
    assert df_mapped.iloc[0]["amount"] == "10000"  # Values untouched


def test_map_columns_synonyms():
    """Test 2: Alternate synonyms map to the correct canonical fields."""
    df_raw = pd.DataFrame({
        "Txn ID": ["T001"],
        "Posting Date": ["2025-04-01"],
        "Ledger Name": ["Office Supplies"],
        "Vendor": ["XYZ Corp"],
        "Value": ["25000"],
        "Debit/Credit": ["Dr"],
        "Description": ["Office chairs"],
        "Ref No": ["INV-999"],
    })

    df_mapped = map_columns_to_schema(df_raw, "csv")

    assert "transaction_id" in df_mapped.columns
    assert "entry_date" in df_mapped.columns
    assert "account_head" in df_mapped.columns
    assert "counterparty_name" in df_mapped.columns
    assert "amount" in df_mapped.columns
    assert "debit_credit" in df_mapped.columns
    assert "narration" in df_mapped.columns
    assert "reference_no" in df_mapped.columns


def test_map_columns_tally_intermediate():
    """Test 3: Intermediate columns from parse_tally_xml map to canonical schema."""
    df_tally = pd.DataFrame({
        "voucher_number": ["V001"],
        "date": ["20250401"],
        "voucher_type": ["Payment"],
        "reference_no": ["REF-101"],
        "party_name": ["ABC Ltd"],
        "ledger_name": ["HDFC Bank"],
        "amount": [10000.0],
        "debit_credit": ["Cr"],
        "narration": ["Vendor payment"],
    })

    df_mapped = map_columns_to_schema(df_tally, "tally_xml")

    assert "transaction_id" in df_mapped.columns
    assert "entry_date" in df_mapped.columns
    assert "account_head" in df_mapped.columns
    assert "counterparty_name" in df_mapped.columns
    assert "amount" in df_mapped.columns
    assert "debit_credit" in df_mapped.columns
    assert df_mapped.iloc[0]["transaction_id"] == "V001"
    assert df_mapped.iloc[0]["account_head"] == "HDFC Bank"
    assert df_mapped.iloc[0]["counterparty_name"] == "ABC Ltd"


def test_map_columns_case_and_whitespace():
    """Test 4: Case and surrounding whitespace variations are handled smoothly."""
    df_raw = pd.DataFrame({
        "  AMOUNT  ": [5000],
        "Txn-Date": ["2025-05-01"],
        "PARTY NAME": ["Client Corp"],
    })

    df_mapped = map_columns_to_schema(df_raw, "excel")

    assert list(df_mapped.columns) == ["amount", "entry_date", "counterparty_name"]


def test_map_columns_collision_detection():
    """Test 5: Multiple columns mapping to the same canonical target raise ValueError."""
    df_raw = pd.DataFrame({
        "Amount": [100],
        "Transaction Amount": [100],
    })

    with pytest.raises(ValueError, match="Ambiguous column mapping"):
        map_columns_to_schema(df_raw, "csv")


def test_map_columns_preserves_unknown_columns():
    """Test 6: Unrecognized source columns are preserved without data loss."""
    df_raw = pd.DataFrame({
        "Txn ID": ["T1"],
        "Amount": [100],
        "Cost_Center": ["CC_North"],
        "Internal_Notes": ["Audited by Vardh"],
    })

    df_mapped = map_columns_to_schema(df_raw, "csv")

    assert "transaction_id" in df_mapped.columns
    assert "amount" in df_mapped.columns
    assert "Cost_Center" in df_mapped.columns
    assert "Internal_Notes" in df_mapped.columns
    assert df_mapped.iloc[0]["Cost_Center"] == "CC_North"


def test_map_columns_missing_optional_fields():
    """Test 7: Missing optional fields do not crash the mapper."""
    df_raw = pd.DataFrame({
        "Date": ["2025-01-01"],
        "Amount": [100],
    })

    df_mapped = map_columns_to_schema(df_raw, "csv")

    assert list(df_mapped.columns) == ["entry_date", "amount"]


def test_map_columns_unsupported_source_format():
    """Test 8: Unsupported source format raises ValueError."""
    df = pd.DataFrame({"Amount": [100]})
    assert list(map_columns_to_schema(df, "json").columns) == ["amount"]
    with pytest.raises(ValueError, match="Unsupported source format: 'parquet'"):
        map_columns_to_schema(df, "parquet")


def test_map_columns_invalid_dataframe():
    """Test 9: Passing non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        map_columns_to_schema([{"Amount": 100}], "csv")


def test_map_columns_no_mappable_columns():
    """Test 10: DataFrame with completely unrecognizable columns raises ValueError."""
    df = pd.DataFrame({"Foo": [1], "Bar": [2]})
    with pytest.raises(ValueError, match="No canonical columns could be mapped"):
        map_columns_to_schema(df, "csv")


def test_map_columns_empty_dataframe():
    """Test 11: Completely empty DataFrame returns empty copy."""
    df = pd.DataFrame()
    df_mapped = map_columns_to_schema(df, "csv")
    assert df_mapped.empty
    assert len(df_mapped.columns) == 0


def test_integration_csv_to_mapper(tmp_path: Path):
    """Test 12: Pipeline integration: load_csv -> map_columns_to_schema."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        "Voucher No,Posting Date,Ledger Name,Party,Amount,Dr/Cr,Narration\n"
        "V001,01-04-2025,Bank,ABC Ltd,10000,Dr,Payment\n",
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_canonical = map_columns_to_schema(df_raw, "csv")

    assert "transaction_id" in df_canonical.columns
    assert "entry_date" in df_canonical.columns
    assert "account_head" in df_canonical.columns
    assert "counterparty_name" in df_canonical.columns
    assert "amount" in df_canonical.columns
    assert "debit_credit" in df_canonical.columns
    assert "narration" in df_canonical.columns
    assert df_canonical.iloc[0]["transaction_id"] == "V001"


def test_integration_excel_to_mapper(tmp_path: Path):
    """Test 13: Pipeline integration: load_excel -> map_columns_to_schema."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Txn ID": ["T100"],
        "Date": ["2025-04-01"],
        "Account": ["Sales"],
        "Customer": ["XYZ Corp"],
        "Value": ["50000"],
        "Dr/Cr": ["Cr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_canonical = map_columns_to_schema(df_raw, "excel")

    assert "transaction_id" in df_canonical.columns
    assert "entry_date" in df_canonical.columns
    assert "account_head" in df_canonical.columns
    assert "counterparty_name" in df_canonical.columns
    assert "amount" in df_canonical.columns
    assert "debit_credit" in df_canonical.columns
    assert df_canonical.iloc[0]["transaction_id"] == "T100"


def test_integration_tally_to_mapper(tmp_path: Path):
    """Test 14: Pipeline integration: parse_tally_xml -> map_columns_to_schema."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250401</DATE>"
        "<VOUCHERNUMBER>V101</VOUCHERNUMBER>"
        "<PARTYLEDGERNAME>ABC Ltd</PARTYLEDGERNAME>"
        "<ALLLEDGERENTRIES.LIST>"
        "<LEDGERNAME>HDFC Bank</LEDGERNAME>"
        "<AMOUNT>10000</AMOUNT>"
        "<ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>"
        "</ALLLEDGERENTRIES.LIST>"
        "</VOUCHER></BODY></ENVELOPE>",
        encoding="utf-8"
    )

    df_raw = parse_tally_xml(file_path)
    df_canonical = map_columns_to_schema(df_raw, "tally_xml")

    assert "transaction_id" in df_canonical.columns
    assert "entry_date" in df_canonical.columns
    assert "account_head" in df_canonical.columns
    assert "counterparty_name" in df_canonical.columns
    assert "amount" in df_canonical.columns
    assert "debit_credit" in df_canonical.columns
    assert df_canonical.iloc[0]["transaction_id"] == "V101"
    assert df_canonical.iloc[0]["account_head"] == "HDFC Bank"

"""
QA Test Suite for Ingestion Functions 1-5:
1. load_csv
2. load_excel
3. parse_tally_xml
4. detect_source_format
5. map_columns_to_schema

Edge cases covered:
- Malformed CSV, empty files, non-UTF8 encodings, null bytes, delimiter limitations
- Multi-sheet Excel, blank sheets, formulas, uncalculated values, legacy .xls
- Tally XML missing vouchers, missing ledger entries, malformed XML, namespaces, unescaped &
- File extension vs content mismatches, 4KB sniff limit, dotfiles in detect_source_format
- Column aliases, casing differences, spacing/hyphenation weaknesses, collisions in map_columns_to_schema
"""

from datetime import date
from pathlib import Path
import openpyxl
import pandas as pd
import pytest

from backend.app.ingestion.loaders import (
    CANONICAL_ALIASES,
    REQUIRED_CANONICAL_COLUMNS,
    detect_source_format,
    load_csv,
    load_excel,
    map_columns_to_schema,
    parse_tally_xml,
)


# =====================================================================
# 1. load_csv Edge Cases
# =====================================================================

class TestLoadCsvEdgeCases:
    """Edge-case tests for load_csv."""

    def test_load_csv_whitespace_only_file(self, tmp_path: Path):
        """CSV containing only whitespace and newlines raises ValueError (CSV file contains no data)."""
        file_path = tmp_path / "whitespace_only.csv"
        file_path.write_text("   \n\t\n  \n", encoding="utf-8")

        with pytest.raises(ValueError, match="CSV file contains no data"):
            load_csv(file_path)

    def test_load_csv_single_newline(self, tmp_path: Path):
        """CSV containing only a single newline character raises ValueError."""
        file_path = tmp_path / "single_newline.csv"
        file_path.write_text("\n", encoding="utf-8")

        with pytest.raises(ValueError, match="CSV file contains no data"):
            load_csv(file_path)

    def test_load_csv_latin1_encoding_fallback(self, tmp_path: Path):
        """Latin-1 (ISO-8859-1) encoded file with non-UTF8 bytes succeeds via fallback."""
        file_path = tmp_path / "latin1.csv"
        # 0xe9 is 'é' in Latin-1, which is invalid UTF-8 and triggers UnicodeDecodeError
        file_path.write_bytes(b"Transaction ID,Account,Amount\nTX101,Caf\xe9 Cr\xe8me,500\n")

        df = load_csv(file_path)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (1, 3)
        assert "Caf" in df.iloc[0]["Account"]

    def test_load_csv_utf16_mojibake_silent_fallback_weakness(self, tmp_path: Path):
        """
        Documented weakness: UTF-16 encoded files trigger UnicodeDecodeError under utf-8-sig,
        and fall back to latin1, silently producing mojibake and null-byte artifacts without raising an error.
        """
        file_path = tmp_path / "utf16_data.csv"
        content = "Transaction ID,Date,Amount\nTX001,2025-01-01,1000\n"
        file_path.write_bytes(content.encode("utf-16"))

        df = load_csv(file_path)
        assert isinstance(df, pd.DataFrame)
        # Because latin1 decodes null bytes literally, column names contain garbled bytes
        assert "Transaction ID" not in df.columns  # Column name is corrupted

    def test_load_csv_unclosed_quotes_raises_parser_error(self, tmp_path: Path):
        """CSV containing unclosed quotes raises ParserError."""
        file_path = tmp_path / "unclosed_quotes.csv"
        file_path.write_text('ID,Description,Amount\n1,"Unclosed quote string,500\n2,Normal,200\n', encoding="utf-8")

        with pytest.raises(pd.errors.ParserError):
            load_csv(file_path)

    def test_load_csv_ragged_rows_raises_parser_error(self, tmp_path: Path):
        """CSV with inconsistent number of fields per row raises ParserError."""
        file_path = tmp_path / "ragged.csv"
        file_path.write_text("Col1,Col2\nVal1,Val2\nVal1,Val2,ExtraVal,AnotherExtra\n", encoding="utf-8")

        with pytest.raises(pd.errors.ParserError):
            load_csv(file_path)

    def test_load_csv_null_bytes_parsing(self, tmp_path: Path):
        """CSV containing embedded null bytes is parsed without crashing."""
        file_path = tmp_path / "null_byte.csv"
        file_path.write_bytes(b"ID,Name,Amount\n1,\x00,100\n")

        df = load_csv(file_path)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (1, 3)

    def test_load_csv_semicolon_delimiter_limitation(self, tmp_path: Path):
        """
        Documented limitation: CSV with semicolon delimiter (common in European exports)
        is parsed as a single combined column rather than separate columns.
        """
        file_path = tmp_path / "semicolon.csv"
        file_path.write_text("Date;Account;Amount\n2025-01-01;Bank;1000\n", encoding="utf-8")

        df = load_csv(file_path)
        assert df.shape == (1, 1)
        assert df.columns[0] == "Date;Account;Amount"

    def test_load_csv_trailing_commas(self, tmp_path: Path):
        """CSV with extra trailing commas in header creates Unnamed trailing column."""
        file_path = tmp_path / "trailing_commas.csv"
        file_path.write_text("ID,Amount,\n1,100,\n", encoding="utf-8")

        df = load_csv(file_path)
        assert df.shape == (1, 3)
        assert any("Unnamed" in col for col in df.columns)


# =====================================================================
# 2. load_excel Edge Cases
# =====================================================================

class TestLoadExcelEdgeCases:
    """Edge-case tests for load_excel."""

    def test_load_excel_three_sheets_loads_first_deterministic(self, tmp_path: Path):
        """Workbook with 3 sheets deterministically loads sheet index 0."""
        file_path = tmp_path / "three_sheets.xlsx"
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            pd.DataFrame({"Sheet": ["Alpha"], "Val": [1]}).to_excel(writer, sheet_name="Alpha", index=False)
            pd.DataFrame({"Sheet": ["Beta"], "Val": [2]}).to_excel(writer, sheet_name="Beta", index=False)
            pd.DataFrame({"Sheet": ["Gamma"], "Val": [3]}).to_excel(writer, sheet_name="Gamma", index=False)

        df = load_excel(file_path)
        assert df.shape == (1, 2)
        assert df.iloc[0]["Sheet"] == "Alpha"

    def test_load_excel_blank_sheet0_with_data_in_sheet1_fails(self, tmp_path: Path):
        """
        Documented behavior/limitation: If sheet index 0 is completely blank,
        load_excel raises ValueError even if sheet index 1 contains valid data.
        """
        file_path = tmp_path / "blank_first_sheet.xlsx"
        wb = openpyxl.Workbook()
        ws_blank = wb.active
        ws_blank.title = "CoverSheet"
        ws_data = wb.create_sheet(title="Transactions")
        ws_data.append(["Txn ID", "Amount"])
        ws_data.append(["TX001", 5000])
        wb.save(file_path)

        with pytest.raises(ValueError, match="Excel sheet contains no data"):
            load_excel(file_path)

    def test_load_excel_completely_blank_workbook_raises_value_error(self, tmp_path: Path):
        """Excel workbook with completely empty active sheet raises ValueError."""
        file_path = tmp_path / "completely_blank.xlsx"
        wb = openpyxl.Workbook()
        wb.save(file_path)

        with pytest.raises(ValueError, match="Excel sheet contains no data"):
            load_excel(file_path)

    def test_load_excel_headers_only_zero_rows(self, tmp_path: Path):
        """Worksheet with headers but zero data rows returns a 0-row DataFrame."""
        file_path = tmp_path / "headers_only.xlsx"
        df_in = pd.DataFrame(columns=["Voucher No", "Date", "Ledger", "Amount"])
        df_in.to_excel(file_path, index=False)

        df_out = load_excel(file_path)
        assert isinstance(df_out, pd.DataFrame)
        assert df_out.shape == (0, 4)
        assert list(df_out.columns) == ["Voucher No", "Date", "Ledger", "Amount"]

    def test_load_excel_formula_cells_uncached_evaluation(self, tmp_path: Path):
        """
        Documented behavior: Programmatically written Excel formulas without cached evaluation
        are loaded by openpyxl/pandas as NaN rather than computed values.
        """
        file_path = tmp_path / "formula_test.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Item", "Qty", "Price", "Total"])
        ws.append(["Widget", 10, 50, "=B2*C2"])
        wb.save(file_path)

        df = load_excel(file_path)
        assert df.shape == (1, 4)
        assert df.iloc[0]["Item"] == "Widget"
        assert pd.isna(df.iloc[0]["Total"])

    def test_load_excel_corrupted_extension_mismatch(self, tmp_path: Path):
        """File named .xlsx containing plain text raises ValueError (Invalid or corrupted Excel file)."""
        file_path = tmp_path / "fake_excel.xlsx"
        file_path.write_text("This is plain text, not a zip or excel file", encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid or corrupted Excel file"):
            load_excel(file_path)


# =====================================================================
# 3. parse_tally_xml Edge Cases
# =====================================================================

class TestParseTallyXmlEdgeCases:
    """Edge-case tests for parse_tally_xml."""

    def test_parse_tally_xml_envelope_without_vouchers(self, tmp_path: Path):
        """Valid XML with Tally envelope and body but 0 vouchers returns 0-row DataFrame with all 9 columns."""
        xml_content = """<?xml version="1.0" encoding="utf-8"?>
<ENVELOPE>
    <HEADER><TALLYREQUEST>Export Data</TALLYREQUEST></HEADER>
    <BODY>
        <IMPORTDATA>
            <REQUESTDATA></REQUESTDATA>
        </IMPORTDATA>
    </BODY>
</ENVELOPE>"""
        file_path = tmp_path / "no_vouchers.xml"
        file_path.write_text(xml_content, encoding="utf-8")

        df = parse_tally_xml(file_path)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (0, 9)
        assert list(df.columns) == [
            "voucher_number", "date", "voucher_type", "reference_no",
            "party_name", "ledger_name", "amount", "debit_credit", "narration",
        ]

    def test_parse_tally_xml_voucher_without_ledger_entries(self, tmp_path: Path):
        """Voucher tag present but containing 0 ledger entries produces 0 rows."""
        xml_content = """<ENVELOPE><BODY><VOUCHER VCHTYPE="Journal">
            <DATE>20250401</DATE>
            <VOUCHERNUMBER>J001</VOUCHERNUMBER>
        </VOUCHER></BODY></ENVELOPE>"""
        file_path = tmp_path / "voucher_no_ledgers.xml"
        file_path.write_text(xml_content, encoding="utf-8")

        df = parse_tally_xml(file_path)
        assert df.shape == (0, 9)

    def test_parse_tally_xml_unclosed_tags_raises_value_error(self, tmp_path: Path):
        """Truncated or unclosed XML tags raise ValueError (Malformed or invalid Tally XML file)."""
        file_path = tmp_path / "truncated.xml"
        file_path.write_text("<ENVELOPE><BODY><VOUCHER><DATE>20250401", encoding="utf-8")

        with pytest.raises(ValueError, match="Malformed or invalid Tally XML file"):
            parse_tally_xml(file_path)

    def test_parse_tally_xml_unescaped_ampersand_raises_value_error(self, tmp_path: Path):
        """Unescaped '&' in text is illegal in XML and raises ValueError."""
        xml_content = """<ENVELOPE><BODY><VOUCHER>
            <PARTYLEDGERNAME>Smith & Wesson</PARTYLEDGERNAME>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Cash</LEDGERNAME>
                <AMOUNT>100</AMOUNT>
            </ALLLEDGERENTRIES.LIST>
        </VOUCHER></BODY></ENVELOPE>"""
        file_path = tmp_path / "unescaped_amp.xml"
        file_path.write_text(xml_content, encoding="utf-8")

        with pytest.raises(ValueError, match="Malformed or invalid Tally XML file"):
            parse_tally_xml(file_path)

    def test_parse_tally_xml_whitespace_only_file_raises_value_error(self, tmp_path: Path):
        """File containing only whitespace (stat size > 0) fails XML parsing and raises ValueError."""
        file_path = tmp_path / "whitespace.xml"
        file_path.write_text("   \n\n\t   ", encoding="utf-8")

        with pytest.raises(ValueError, match="Malformed or invalid Tally XML file"):
            parse_tally_xml(file_path)

    def test_parse_tally_xml_non_numeric_amount_preserves_string(self, tmp_path: Path):
        """Non-numeric amount string ('N/A') is preserved as string with debit_credit=None."""
        xml_content = """<ENVELOPE><BODY><VOUCHER>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Suspense</LEDGERNAME>
                <AMOUNT>N/A</AMOUNT>
            </ALLLEDGERENTRIES.LIST>
        </VOUCHER></BODY></ENVELOPE>"""
        file_path = tmp_path / "non_numeric_amt.xml"
        file_path.write_text(xml_content, encoding="utf-8")

        df = parse_tally_xml(file_path)
        assert df.shape == (1, 9)
        assert df.iloc[0]["amount"] == "N/A"
        assert df.iloc[0]["debit_credit"] is None

    def test_parse_tally_xml_with_explicit_namespaces(self, tmp_path: Path):
        """XML with tag namespaces (e.g., <ns:VOUCHER>) is parsed accurately."""
        xml_content = """<tally:ENVELOPE xmlns:tally="http://www.tallysolutions.com">
            <tally:BODY>
                <tally:VOUCHER>
                    <tally:DATE>20250401</tally:DATE>
                    <tally:VOUCHERNUMBER>V900</tally:VOUCHERNUMBER>
                    <tally:ALLLEDGERENTRIES.LIST>
                        <tally:LEDGERNAME>Petty Cash</tally:LEDGERNAME>
                        <tally:AMOUNT>-150</tally:AMOUNT>
                    </tally:ALLLEDGERENTRIES.LIST>
                </tally:VOUCHER>
            </tally:BODY>
        </tally:ENVELOPE>"""
        file_path = tmp_path / "namespaced.xml"
        file_path.write_text(xml_content, encoding="utf-8")

        df = parse_tally_xml(file_path)
        assert df.shape == (1, 9)
        assert df.iloc[0]["voucher_number"] == "V900"
        assert df.iloc[0]["ledger_name"] == "Petty Cash"
        assert df.iloc[0]["amount"] == 150.0
        assert df.iloc[0]["debit_credit"] == "Dr"

    def test_parse_tally_xml_missing_amount_tag(self, tmp_path: Path):
        """Ledger entry without an AMOUNT tag sets amount and debit_credit to None."""
        xml_content = """<ENVELOPE><BODY><VOUCHER>
            <ALLLEDGERENTRIES.LIST>
                <LEDGERNAME>Zero Value Account</LEDGERNAME>
            </ALLLEDGERENTRIES.LIST>
        </VOUCHER></BODY></ENVELOPE>"""
        file_path = tmp_path / "missing_amt.xml"
        file_path.write_text(xml_content, encoding="utf-8")

        df = parse_tally_xml(file_path)
        assert df.shape == (1, 9)
        assert df.iloc[0]["amount"] is None
        assert df.iloc[0]["debit_credit"] is None


# =====================================================================
# 4. detect_source_format Edge Cases
# =====================================================================

class TestDetectSourceFormatEdgeCases:
    """Edge-case tests for detect_source_format."""

    def test_detect_source_format_csv_extension_with_json_content(self, tmp_path: Path):
        """
        Documented behavior: detect_source_format only inspects extension for CSV,
        so a file named .csv containing JSON content returns 'csv'.
        """
        file_path = tmp_path / "fake.csv"
        file_path.write_text('{"type": "json_data", "items": [1, 2, 3]}', encoding="utf-8")

        assert detect_source_format(file_path) == "csv"

    def test_detect_source_format_xlsx_extension_with_text_content(self, tmp_path: Path):
        """
        Documented behavior: detect_source_format only inspects extension for XLSX,
        so a file named .xlsx containing plain text returns 'excel'.
        """
        file_path = tmp_path / "fake.xlsx"
        file_path.write_text("Plain text content, not a zip archive", encoding="utf-8")

        assert detect_source_format(file_path) == "excel"

    def test_detect_source_format_xml_extension_with_csv_content_fails(self, tmp_path: Path):
        """A file named .xml containing CSV content fails Tally sniffing and raises ValueError."""
        file_path = tmp_path / "csv_as_xml.xml"
        file_path.write_text("Date,Account,Amount\n2025-01-01,Cash,100\n", encoding="utf-8")

        with pytest.raises(ValueError, match="not a recognized Tally XML export"):
            detect_source_format(file_path)

    def test_detect_source_format_xml_marker_past_4096_bytes_limitation(self, tmp_path: Path):
        """
        Documented limitation: Sniffer only inspects the first 4096 bytes.
        If Tally markers (<ENVELOPE) appear after byte 4096, it raises ValueError.
        """
        file_path = tmp_path / "padded_tally.xml"
        # 4200 bytes of XML comment padding before the <ENVELOPE> marker
        padding = "<!-- " + ("X" * 4150) + " -->\n"
        content = padding + "<ENVELOPE><BODY><VOUCHER></VOUCHER></BODY></ENVELOPE>"
        file_path.write_text(content, encoding="utf-8")

        with pytest.raises(ValueError, match="not a recognized Tally XML export"):
            detect_source_format(file_path)

    def test_detect_source_format_accepts_legacy_xls(self, tmp_path: Path):
        """Legacy Excel files route through the Excel loader."""
        file_path = tmp_path / "legacy_ledger.xls"
        file_path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")  # Standard OLE header

        assert detect_source_format(file_path) == "excel"

    def test_detect_source_format_dotfile_without_stem(self, tmp_path: Path):
        """Dotfile '.csv' has empty suffix in pathlib, raising ValueError."""
        file_path = tmp_path / ".csv"
        file_path.write_text("A,B\n1,2\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Unsupported file format: ''"):
            detect_source_format(file_path)

    def test_detect_source_format_empty_xml_file(self, tmp_path: Path):
        """0-byte XML file contains no markers and raises ValueError."""
        file_path = tmp_path / "empty.xml"
        file_path.write_text("", encoding="utf-8")

        with pytest.raises(ValueError, match="not a recognized Tally XML export"):
            detect_source_format(file_path)


# =====================================================================
# 5. map_columns_to_schema Edge Cases
# =====================================================================

class TestMapColumnsToSchemaEdgeCases:
    """Edge-case tests for map_columns_to_schema."""

    def test_map_columns_alias_mixed_casing(self):
        """Aliases with mixed casing map accurately to canonical names."""
        df = pd.DataFrame({
            "tRaNsAcTiOn_iD": ["TX1"],
            "EnTrY_dAtE": ["2025-01-01"],
            "AMOUNT": [5000],
            "Dr/Cr": ["Dr"],
            "pArTy_NaMe": ["Acme Corp"],
        })

        mapped = map_columns_to_schema(df, "csv")
        assert "transaction_id" in mapped.columns
        assert "entry_date" in mapped.columns
        assert "amount" in mapped.columns
        assert "debit_credit" in mapped.columns
        assert "counterparty_name" in mapped.columns

    def test_map_columns_hyphens_in_aliases(self):
        """Aliases containing hyphens map cleanly to snake_case canonical fields."""
        df = pd.DataFrame({
            "txn-date": ["2025-01-01"],
            "ref-no": ["REF-99"],
            "trans-type": ["Payment"],
        })

        mapped = map_columns_to_schema(df, "excel")
        assert "entry_date" in mapped.columns
        assert "reference_no" in mapped.columns
        assert "voucher_type" in mapped.columns

    def test_map_columns_spaced_hyphen_unmapped_weakness(self):
        """
        Documented weakness: Naive replacement of ' ' and '-' with '_' converts 'Txn - ID'
        into 'txn___id' (three underscores), which does not match CANONICAL_ALIASES.
        """
        df = pd.DataFrame({
            "Txn - ID": ["TX001"],
            "Amount": [100],
        })

        mapped = map_columns_to_schema(df, "csv")
        # 'Txn - ID' was NOT recognized as transaction_id and was left unmapped
        assert "Txn - ID" in mapped.columns
        assert "transaction_id" not in mapped.columns

    def test_map_columns_dotted_name_unmapped_weakness(self):
        """
        Documented weakness: Column names with dots (e.g., 'txn.id') are not normalized
        to underscores and fail to map to canonical fields.
        """
        df = pd.DataFrame({
            "txn.id": ["TX001"],
            "Amount": [100],
        })

        mapped = map_columns_to_schema(df, "csv")
        # 'txn.id' was left unmapped
        assert "txn.id" in mapped.columns
        assert "transaction_id" not in mapped.columns

    def test_map_columns_collision_two_different_aliases_same_canonical(self):
        """DataFrame with two distinct aliases mapping to the same target raises ValueError."""
        df = pd.DataFrame({
            "Amount": [100],
            "Value": [100],
        })

        with pytest.raises(ValueError, match="Ambiguous column mapping.*amount"):
            map_columns_to_schema(df, "csv")

    def test_map_columns_collision_canonical_and_alias(self):
        """DataFrame containing both the canonical name and an alias raises ValueError."""
        df = pd.DataFrame({
            "transaction_id": ["TX1"],
            "txn_no": ["TX1"],
        })

        with pytest.raises(ValueError, match="Ambiguous column mapping.*transaction_id"):
            map_columns_to_schema(df, "excel")

    def test_map_columns_collision_duplicate_source_columns(self):
        """DataFrame containing identical duplicate column headers raises ValueError."""
        df = pd.DataFrame([[100, 200]], columns=["Amount", "Amount"])

        with pytest.raises(ValueError, match="Ambiguous column mapping.*amount"):
            map_columns_to_schema(df, "csv")

    def test_map_columns_collision_duplicate_unmapped_columns(self):
        """DataFrame with duplicate unmapped column names triggers duplicate column error."""
        df = pd.DataFrame([[1, 2, 3]], columns=["Date", "CustomCol", "CustomCol"])

        with pytest.raises(ValueError, match="Column renaming results in duplicate column names"):
            map_columns_to_schema(df, "csv")

    def test_map_columns_no_canonical_columns_raises_error(self):
        """DataFrame with only completely unrecognized columns raises ValueError."""
        df = pd.DataFrame({
            "Department": ["Sales"],
            "Region": ["North"],
            "Manager": ["Alice"],
        })

        with pytest.raises(ValueError, match="No canonical columns could be mapped from source DataFrame"):
            map_columns_to_schema(df, "csv")

    def test_map_columns_integer_column_names_raise_error(self):
        """DataFrame with numeric/integer column headers raises ValueError."""
        df = pd.DataFrame([[100, 200]], columns=[0, 1])

        with pytest.raises(ValueError, match="No canonical columns could be mapped from source DataFrame"):
            map_columns_to_schema(df, "csv")

    def test_map_columns_empty_dataframe_with_columns_preserved(self):
        """0-row DataFrame with recognized columns maps column headers successfully."""
        df = pd.DataFrame(columns=["Voucher No", "Posting Date", "Ledger Name", "Amount"])

        mapped = map_columns_to_schema(df, "csv")
        assert mapped.empty
        assert list(mapped.columns) == ["transaction_id", "entry_date", "account_head", "amount"]

    def test_map_columns_all_14_canonical_fields_mapped(self):
        """Verifies that all 14 canonical fields can be mapped simultaneously without conflict."""
        source_data = {
            "txn_id": ["T1"],
            "posting_date": ["2025-04-01"],
            "vch_type": ["Payment"],
            "ledger_name": ["Rent"],
            "vendor_name": ["Landlord Ltd"],
            "net_amount": [50000],
            "dr_cr": ["Dr"],
            "remarks": ["April rent"],
            "inv_no": ["INV-001"],
            "created_at": ["2025-04-01 10:00:00"],
            "group_name": ["Indirect Expenses"],
            "gstin": ["27AAAAA0000A1Z5"],
            "username": ["admin"],
            "curr": ["INR"],
        }
        df = pd.DataFrame(source_data)
        mapped = map_columns_to_schema(df, "csv")

        expected_canonical = [
            "transaction_id",
            "entry_date",
            "voucher_type",
            "account_head",
            "counterparty_name",
            "amount",
            "debit_credit",
            "narration",
            "reference_no",
            "posting_timestamp",
            "account_group",
            "counterparty_gstin",
            "created_by",
            "currency",
        ]
        assert list(mapped.columns) == expected_canonical

    def test_map_columns_format_parameter_validation(self):
        """Supported additions map while unsupported source formats raise ValueError."""
        df = pd.DataFrame({"Amount": [100]})
        assert list(map_columns_to_schema(df, "json").columns) == ["amount"]

        with pytest.raises(ValueError, match="Unsupported source format: 'parquet'"):
            map_columns_to_schema(df, "parquet")

        with pytest.raises(ValueError, match="Unsupported source format: ''"):
            map_columns_to_schema(df, "")

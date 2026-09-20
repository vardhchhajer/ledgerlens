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
)


def test_standardize_amounts_plain_numeric():
    """Test 1: Plain integer and float values are normalized to non-negative float64."""
    df = pd.DataFrame({
        "amount": [25000, 25000.75],
    })

    res = standardize_amounts(df)

    assert pd.api.types.is_float_dtype(res["amount"])
    assert res.iloc[0]["amount"] == 25000.0
    assert res.iloc[1]["amount"] == 25000.75


def test_standardize_amounts_commas_and_indian_format():
    """Test 2: Western and Indian comma-separated strings normalize correctly."""
    df = pd.DataFrame({
        "amount": ["25,000", "12,34,567.89"],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["amount"] == 25000.0
    assert res.iloc[1]["amount"] == 1234567.89


def test_standardize_amounts_currency_symbols_and_whitespace():
    """Test 3: Currency symbols and surrounding whitespace are stripped."""
    df = pd.DataFrame({
        "amount": ["₹25,000", " $ 1,500.50 ", "€100"],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["amount"] == 25000.0
    assert res.iloc[0]["currency"] == "INR"
    assert res.iloc[1]["amount"] == 1500.50
    assert res.iloc[1]["currency"] == "USD"
    assert res.iloc[2]["amount"] == 100.0
    assert res.iloc[2]["currency"] == "EUR"


def test_standardize_amounts_parentheses():
    """Test 4: Accounting parentheses indicate Dr (outflow) and yield positive magnitude."""
    df = pd.DataFrame({
        "amount": ["(25,000)"],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["amount"] == 25000.0
    assert res.iloc[0]["debit_credit"] == "Dr"


def test_standardize_amounts_negative_signs():
    """Test 5: Negative signs indicate Dr and yield positive magnitude."""
    df = pd.DataFrame({
        "amount": ["-25,000", -1500],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["amount"] == 25000.0
    assert res.iloc[0]["debit_credit"] == "Dr"
    assert res.iloc[1]["amount"] == 1500.0
    assert res.iloc[1]["debit_credit"] == "Dr"


def test_standardize_amounts_explicit_dr_cr_precedence():
    """Test 6: Explicit Dr/Cr metadata overrides raw sign indications."""
    df = pd.DataFrame({
        "amount": [-25000, 10000, 5000],
        "debit_credit": ["Cr", "Debit", "c"],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["amount"] == 25000.0
    assert res.iloc[0]["debit_credit"] == "Cr"  # Explicit Cr preserved over negative sign
    assert res.iloc[1]["debit_credit"] == "Dr"  # 'Debit' normalized to 'Dr'
    assert res.iloc[2]["debit_credit"] == "Cr"  # 'c' normalized to 'Cr'


def test_standardize_amounts_missing_and_invalid():
    """Test 7: Missing and unparseable values become np.nan without converting to 0."""
    df = pd.DataFrame({
        "amount": [None, "", np.nan, "abc", "₹unknown"],
    })

    res = standardize_amounts(df)

    assert pd.isna(res.iloc[0]["amount"])
    assert pd.isna(res.iloc[1]["amount"])
    assert pd.isna(res.iloc[2]["amount"])
    assert pd.isna(res.iloc[3]["amount"])
    assert pd.isna(res.iloc[4]["amount"])


def test_standardize_amounts_zero_preservation():
    """Test 8: Genuine zero transactions are preserved as 0.0, not NaN."""
    df = pd.DataFrame({
        "amount": [0, 0.0, "0", "0.00"],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["amount"] == 0.0
    assert res.iloc[1]["amount"] == 0.0
    assert res.iloc[2]["amount"] == 0.0
    assert res.iloc[3]["amount"] == 0.0


def test_standardize_amounts_currency_default_and_preservation():
    """Test 9: Default currency is INR unless explicitly provided or detected."""
    df = pd.DataFrame({
        "amount": [100, 200],
        "currency": ["USD", None],
    })

    res = standardize_amounts(df)

    assert res.iloc[0]["currency"] == "USD"
    assert res.iloc[1]["currency"] == "INR"


def test_standardize_amounts_missing_column():
    """Test 10: Missing required 'amount' column raises ValueError."""
    df = pd.DataFrame({"debit_credit": ["Dr"]})
    with pytest.raises(ValueError, match="missing required column: 'amount'"):
        standardize_amounts(df)


def test_standardize_amounts_invalid_input_type():
    """Test 11: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        standardize_amounts({"amount": [100]})


def test_standardize_amounts_empty_dataframe():
    """Test 12: Empty DataFrame with amount column returns empty copy."""
    df = pd.DataFrame(columns=["amount"])
    res = standardize_amounts(df)
    assert res.empty
    assert pd.api.types.is_float_dtype(res["amount"])


def test_standardize_amounts_preserves_unrelated_columns_and_order():
    """Test 13: Unrelated columns, values, and exact row ordering are preserved."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2"],
        "entry_date": ["2025-04-01", "2025-04-02"],
        "account_head": ["Bank", "Sales"],
        "amount": ["₹10,000", "₹20,000"],
        "narration": ["Note A", "Note B"],
    })

    res = standardize_amounts(df)

    assert list(res["transaction_id"]) == ["T1", "T2"]
    assert list(res["account_head"]) == ["Bank", "Sales"]
    assert list(res["amount"]) == [10000.0, 20000.0]
    assert list(res["narration"]) == ["Note A", "Note B"]


def test_standardize_amounts_benford_and_ml_compatibility():
    """Test 14: Output amounts support Benford first-digit extraction and log features."""
    df = pd.DataFrame({
        "amount": ["₹1,000", "₹2,500", "₹95,000"],
    })

    res = standardize_amounts(df)

    # Benford first-digit check
    first_digits = [int(str(v)[0]) for v in res["amount"]]
    assert first_digits == [1, 2, 9]

    # ML log transform check (should not raise math domain errors)
    log_amounts = np.log1p(res["amount"])
    assert len(log_amounts) == 3
    assert not log_amounts.isna().any()


def test_standardize_amounts_duplicate_detection_compatibility():
    """Test 15: Varied string and numeric representations evaluate to identical amounts."""
    df = pd.DataFrame({
        "amount": ["₹25,000", "25,000", 25000.00, "25000"],
    })

    res = standardize_amounts(df)

    assert res["amount"].nunique() == 1
    assert res.iloc[0]["amount"] == 25000.0


def test_integration_csv_pipeline_amount(tmp_path: Path):
    """Test 16: End-to-end integration: CSV -> load_csv -> map -> dates -> amounts."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Amount,Dr/Cr\n'
        'T1,01/04/2025,Bank,"₹25,000",Dr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_final = standardize_amounts(df_dated)

    assert df_final.iloc[0]["amount"] == 25000.0
    assert df_final.iloc[0]["debit_credit"] == "Dr"
    assert df_final.iloc[0]["currency"] == "INR"


def test_integration_excel_pipeline_amount(tmp_path: Path):
    """Test 17: End-to-end integration: Excel -> load_excel -> map -> dates -> amounts."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1"],
        "Posting Date": ["2025-04-01"],
        "Account": ["Vendor"],
        "Amount": ["(15,000.50)"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_final = standardize_amounts(df_dated)

    assert df_final.iloc[0]["amount"] == 15000.50
    assert df_final.iloc[0]["debit_credit"] == "Dr"  # Inferred from parentheses


def test_integration_tally_pipeline_amount(tmp_path: Path):
    """Test 18: End-to-end integration: Tally XML -> parse -> map -> dates -> amounts."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250401</DATE>"
        "<VOUCHERNUMBER>V001</VOUCHERNUMBER>"
        "<ALLLEDGERENTRIES.LIST>"
        "<LEDGERNAME>Rent Expense</LEDGERNAME>"
        "<AMOUNT>-50000</AMOUNT>"
        "<ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>"
        "</ALLLEDGERENTRIES.LIST>"
        "<ALLLEDGERENTRIES.LIST>"
        "<LEDGERNAME>Bank Account</LEDGERNAME>"
        "<AMOUNT>50000</AMOUNT>"
        "<ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>"
        "</ALLLEDGERENTRIES.LIST>"
        "</VOUCHER></BODY></ENVELOPE>",
        encoding="utf-8"
    )

    df_raw = parse_tally_xml(file_path)
    df_mapped = map_columns_to_schema(df_raw, "tally_xml")
    df_dated = standardize_dates(df_mapped)
    df_final = standardize_amounts(df_dated)

    assert df_final.shape == (2, 10)
    assert list(df_final["amount"]) == [50000.0, 50000.0]
    assert list(df_final["debit_credit"]) == ["Dr", "Cr"]
    assert list(df_final["currency"]) == ["INR", "INR"]

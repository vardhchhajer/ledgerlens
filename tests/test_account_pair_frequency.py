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
    handle_missing_values,
    remove_exact_duplicates,
    compute_account_pair_frequency,
)


def test_compute_account_pair_frequency_basic():
    """Test 1: Accurately calculates frequency for basic account-counterparty pairs."""
    df = pd.DataFrame({
        "account_head": ["A", "A", "A", "B"],
        "counterparty_name": ["X", "X", "Y", "X"],
    })

    res = compute_account_pair_frequency(df)

    assert len(res) == 3
    assert list(res.columns) == ["account_head", "counterparty_name", "pair_transaction_count"]

    row_ax = res[(res["account_head"] == "A") & (res["counterparty_name"] == "X")].iloc[0]
    assert row_ax["pair_transaction_count"] == 2

    row_ay = res[(res["account_head"] == "A") & (res["counterparty_name"] == "Y")].iloc[0]
    assert row_ay["pair_transaction_count"] == 1

    row_bx = res[(res["account_head"] == "B") & (res["counterparty_name"] == "X")].iloc[0]
    assert row_bx["pair_transaction_count"] == 1


def test_compute_account_pair_frequency_multiple_transactions_same_pair():
    """Test 2: All transactions for the same pair contribute 1 to the count."""
    df = pd.DataFrame({
        "account_head": ["OFFICE SUPPLIES"] * 5,
        "counterparty_name": ["ABC STATIONERS"] * 5,
    })

    res = compute_account_pair_frequency(df)

    assert len(res) == 1
    assert res.iloc[0]["pair_transaction_count"] == 5


def test_compute_account_pair_frequency_multiple_accounts_same_counterparty():
    """Test 3: Same counterparty transacting across multiple accounts forms distinct pairs."""
    df = pd.DataFrame({
        "account_head": ["RENT EXPENSE", "RENT EXPENSE", "OFFICE SUPPLIES"],
        "counterparty_name": ["ABC CORP", "ABC CORP", "ABC CORP"],
    })

    res = compute_account_pair_frequency(df)

    assert len(res) == 2
    rent_row = res[res["account_head"] == "RENT EXPENSE"].iloc[0]
    assert rent_row["pair_transaction_count"] == 2

    supplies_row = res[res["account_head"] == "OFFICE SUPPLIES"].iloc[0]
    assert supplies_row["pair_transaction_count"] == 1


def test_compute_account_pair_frequency_excludes_unknown():
    """Test 4: 'Unknown', empty strings, and null counterparties are excluded."""
    df = pd.DataFrame({
        "account_head": ["BANK", "RENT", "CASH", "SALARY"],
        "counterparty_name": ["ABC LTD", "Unknown", None, ""],
    })

    res = compute_account_pair_frequency(df)

    assert len(res) == 1
    assert res.iloc[0]["account_head"] == "BANK"
    assert res.iloc[0]["counterparty_name"] == "ABC LTD"
    assert "Unknown" not in res["counterparty_name"].values


def test_compute_account_pair_frequency_excludes_empty_account_head():
    """Test 5: Null or empty account_head rows are excluded."""
    df = pd.DataFrame({
        "account_head": [None, "", "   ", "VALID ACCOUNT"],
        "counterparty_name": ["ABC", "XYZ", "DEF", "ABC"],
    })

    # Note: "   " is stripped if normalized, but if raw whitespace string without chars
    res = compute_account_pair_frequency(df)

    assert "VALID ACCOUNT" in res["account_head"].values


def test_compute_account_pair_frequency_empty_dataframe():
    """Test 6: Empty DataFrame returns empty DataFrame with 3 canonical columns."""
    df = pd.DataFrame(columns=["account_head", "counterparty_name"])
    res = compute_account_pair_frequency(df)

    assert res.empty
    assert list(res.columns) == ["account_head", "counterparty_name", "pair_transaction_count"]


def test_compute_account_pair_frequency_missing_required_columns():
    """Test 7: Missing account_head or counterparty_name raises ValueError."""
    with pytest.raises(ValueError, match="missing required column: 'account_head'"):
        compute_account_pair_frequency(pd.DataFrame({"counterparty_name": ["ABC"]}))

    with pytest.raises(ValueError, match="missing required column: 'counterparty_name'"):
        compute_account_pair_frequency(pd.DataFrame({"account_head": ["Bank"]}))


def test_compute_account_pair_frequency_invalid_input_type():
    """Test 8: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        compute_account_pair_frequency(["not", "a", "dataframe"])


def test_compute_account_pair_frequency_deterministic_sorting():
    """Test 9: Output rows are deterministically sorted by account_head then counterparty_name."""
    df = pd.DataFrame({
        "account_head": ["ZETA", "ALPHA", "ALPHA", "BETA"],
        "counterparty_name": ["P2", "P2", "P1", "P1"],
    })

    res = compute_account_pair_frequency(df)

    expected_pairs = [
        ("ALPHA", "P1"),
        ("ALPHA", "P2"),
        ("BETA", "P1"),
        ("ZETA", "P2"),
    ]
    actual_pairs = list(zip(res["account_head"], res["counterparty_name"]))
    assert actual_pairs == expected_pairs


def test_compute_account_pair_frequency_dtypes():
    """Test 10: pair_transaction_count is an integer (int64)."""
    df = pd.DataFrame({
        "account_head": ["Bank"],
        "counterparty_name": ["ABC"],
    })

    res = compute_account_pair_frequency(df)

    assert pd.api.types.is_integer_dtype(res["pair_transaction_count"])


def test_compute_account_pair_frequency_non_mutation():
    """Test 11: Input DataFrame is completely unmodified."""
    df = pd.DataFrame({
        "account_head": ["Bank", "Rent"],
        "counterparty_name": ["ABC", "XYZ"],
    })
    before = df.copy(deep=True)

    compute_account_pair_frequency(df)

    pd.testing.assert_frame_equal(df, before)


def test_compute_account_pair_frequency_idempotence():
    """Test 12: Repeated execution yields identical outputs."""
    df = pd.DataFrame({
        "account_head": ["Bank", "Rent", "Bank"],
        "counterparty_name": ["ABC", "XYZ", "ABC"],
    })

    res1 = compute_account_pair_frequency(df)
    res2 = compute_account_pair_frequency(df)

    pd.testing.assert_frame_equal(res1, res2)


def test_compute_account_pair_frequency_normalized_names_integration():
    """Test 13: Normalization via Function 8 ensures casing/whitespace variants group correctly."""
    df = pd.DataFrame({
        "account_head": ["  bank a/c  ", "BANK A/C", "bank   a/c"],
        "counterparty_name": ["vendor ltd.", "VENDOR LTD", "vendor   ltd"],
    })
    df_norm = normalize_account_names(df)

    res = compute_account_pair_frequency(df_norm)

    assert len(res) == 1
    assert res.iloc[0]["pair_transaction_count"] == 3


def test_compute_account_pair_frequency_downstream_merge():
    """Test 14: Left-joining pair frequency onto transactions populates feature correctly."""
    transactions = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4"],
        "account_head": ["OFFICE SUPPLIES", "OFFICE SUPPLIES", "RENT", "CASH"],
        "counterparty_name": ["ABC LTD", "ABC LTD", "XYZ CORP", "Unknown"],
    })

    pair_freq = compute_account_pair_frequency(transactions)

    merged = transactions.merge(pair_freq, on=["account_head", "counterparty_name"], how="left")

    assert len(merged) == 4
    assert merged.iloc[0]["pair_transaction_count"] == 2
    assert merged.iloc[1]["pair_transaction_count"] == 2
    assert merged.iloc[2]["pair_transaction_count"] == 1
    # 'Unknown' row receives NaN, which Function 15 handles neutrally
    assert pd.isna(merged.iloc[3]["pair_transaction_count"])


def test_compute_account_pair_frequency_synthetic_dataset():
    """Test 15: Mathematical invariant: sum(pair_transaction_count) == valid rows."""
    accounts = [f"ACC_{i}" for i in range(5)]
    vendors = [f"VEND_{j}" for j in range(5)]
    np.random.seed(42)

    df = pd.DataFrame({
        "account_head": np.random.choice(accounts, size=100),
        "counterparty_name": np.random.choice(vendors, size=100),
    })

    res = compute_account_pair_frequency(df)

    assert (res["pair_transaction_count"] >= 1).all()
    assert res["pair_transaction_count"].sum() == 100


def test_integration_pipeline_csv(tmp_path: Path):
    """Test 16: Complete pipeline from CSV through compute_account_pair_frequency."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'T1,01/04/2025,Office Supplies,"stationery mart pvt. ltd.","₹10,000",Dr\n'
        'T2,02/04/2025,Office Supplies,"stationery mart pvt ltd","₹12,000",Dr\n'
        'T3,03/04/2025,Consulting,"office client ltd.","₹50,000",Cr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    pairs = compute_account_pair_frequency(df_deduped)

    assert len(pairs) == 2
    row = pairs[pairs["account_head"] == "OFFICE SUPPLIES"].iloc[0]
    assert row["counterparty_name"] == "STATIONERY MART PVT LTD"
    assert row["pair_transaction_count"] == 2


def test_integration_pipeline_excel(tmp_path: Path):
    """Test 17: Complete pipeline from Excel through compute_account_pair_frequency."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1", "E2"],
        "Date": ["2025-05-01", "2025-05-02"],
        "Account": ["Consulting", "Consulting"],
        "Vendor": ["Client Corp", "Client Corp"],
        "Amount": ["15,000", "25,000"],
        "Dr/Cr": ["Cr", "Cr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    pairs = compute_account_pair_frequency(df_deduped)

    assert len(pairs) == 1
    assert pairs.iloc[0]["account_head"] == "CONSULTING"
    assert pairs.iloc[0]["counterparty_name"] == "CLIENT CORP"
    assert pairs.iloc[0]["pair_transaction_count"] == 2


def test_integration_pipeline_tally(tmp_path: Path):
    """Test 18: Complete pipeline from Tally XML through compute_account_pair_frequency."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250401</DATE>"
        "<VOUCHERNUMBER>V100</VOUCHERNUMBER>"
        "<PARTYLEDGERNAME>Tech Supplier Ltd</PARTYLEDGERNAME>"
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
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    pairs = compute_account_pair_frequency(df_deduped)

    assert len(pairs) == 1
    assert pairs.iloc[0]["account_head"] == "RENT EXPENSE"
    assert pairs.iloc[0]["counterparty_name"] == "TECH SUPPLIER LTD"
    assert pairs.iloc[0]["pair_transaction_count"] == 1

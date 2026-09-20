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
)


def test_normalize_account_names_basic_casing_and_whitespace():
    """Test 1: Leading/trailing whitespace, tabs, and casing are standardized."""
    df = pd.DataFrame({
        "account_head": ["  abc ltd  ", "ABC\tLTD", "ABC   LTD"],
    })

    res = normalize_account_names(df)

    assert list(res["account_head"]) == ["ABC LTD", "ABC LTD", "ABC LTD"]


def test_normalize_account_names_trailing_dot_and_abbreviations():
    """Test 2: Trailing period and dots in corporate abbreviations are cleanly stripped."""
    df = pd.DataFrame({
        "account_head": [
            "ABC LTD.",
            "XYZ PVT. LTD.",
            "GLOBAL CORP.",
            "ACME INC.",
            "SMITH & CO.",
        ],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "ABC LTD"
    assert res.iloc[1]["account_head"] == "XYZ PVT LTD"
    assert res.iloc[2]["account_head"] == "GLOBAL CORP"
    assert res.iloc[3]["account_head"] == "ACME INC"
    assert res.iloc[4]["account_head"] == "SMITH & CO"


def test_normalize_account_names_branch_distinction_preserved():
    """Test 3: Location and branch distinctions must NOT be collapsed."""
    df = pd.DataFrame({
        "account_head": ["ABC LTD - Mumbai", "ABC LTD - Pune"],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "ABC LTD - MUMBAI"
    assert res.iloc[1]["account_head"] == "ABC LTD - PUNE"
    assert res.iloc[0]["account_head"] != res.iloc[1]["account_head"]


def test_normalize_account_names_hyphen_safety_no_collision():
    """Test 4: Internal hyphens in names are preserved to prevent destructive collisions."""
    df = pd.DataFrame({
        "account_head": ["A-B Traders", "AB Traders"],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "A-B TRADERS"
    assert res.iloc[1]["account_head"] == "AB TRADERS"
    assert res.iloc[0]["account_head"] != res.iloc[1]["account_head"]


def test_normalize_account_names_legal_suffixes_not_stripped():
    """Test 5: Legal suffixes are not stripped, preventing entity misidentification."""
    df = pd.DataFrame({
        "account_head": ["ABC LIMITED", "ABC TECHNOLOGIES"],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "ABC LIMITED"
    assert res.iloc[1]["account_head"] == "ABC TECHNOLOGIES"


def test_normalize_account_names_ampersand_spacing():
    """Test 6: Spacing around ampersand is standardized without replacing & with AND."""
    df = pd.DataFrame({
        "account_head": ["ABC  &  CO", "ABC AND CO"],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "ABC & CO"
    assert res.iloc[1]["account_head"] == "ABC AND CO"
    assert res.iloc[0]["account_head"] != res.iloc[1]["account_head"]


def test_normalize_account_names_unicode_support():
    """Test 7: Accented characters and Indic scripts are preserved without corruption."""
    df = pd.DataFrame({
        "account_head": ["José Traders", "हिंदुस्तान Traders"],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "JOSÉ TRADERS"
    assert res.iloc[1]["account_head"] == "हिंदुस्तान TRADERS"


def test_normalize_account_names_missing_and_empty():
    """Test 8: Missing and empty values remain None/NaN without inventing account names."""
    df = pd.DataFrame({
        "account_head": [None, "", np.nan, "   "],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] is None
    assert res.iloc[1]["account_head"] is None
    assert res.iloc[2]["account_head"] is None
    assert res.iloc[3]["account_head"] is None


def test_normalize_account_names_numeric_ledger_codes():
    """Test 9: Numeric ledger codes are preserved cleanly as strings."""
    df = pd.DataFrame({
        "account_head": [1001, 1002.0],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["account_head"] == "1001"
    assert res.iloc[1]["account_head"] == "1002"


def test_normalize_account_names_affects_only_target_columns():
    """Test 10: Only account_head, counterparty_name, and account_group are touched."""
    df = pd.DataFrame({
        "transaction_id": ["tx-001"],
        "account_head": ["office rent a/c."],
        "counterparty_name": ["landlord pvt. ltd."],
        "account_group": ["operating expenses"],
        "narration": ["Paid to landlord pvt. ltd. for April rent."],
    })

    res = normalize_account_names(df)

    assert res.iloc[0]["transaction_id"] == "tx-001"  # Untouched
    assert res.iloc[0]["account_head"] == "OFFICE RENT A/C"
    assert res.iloc[0]["counterparty_name"] == "LANDLORD PVT LTD"
    assert res.iloc[0]["account_group"] == "OPERATING EXPENSES"
    assert res.iloc[0]["narration"] == "Paid to landlord pvt. ltd. for April rent."  # Untouched


def test_normalize_account_names_idempotence():
    """Test 11: Normalizing multiple times yields identical results (f(f(x)) = f(x))."""
    df = pd.DataFrame({
        "account_head": ["  abc ltd.  ", "XYZ  -  MUMBAI"],
        "counterparty_name": [" vendor co. ", " vendor 2 "],
    })

    res_once = normalize_account_names(df)
    res_twice = normalize_account_names(res_once)

    pd.testing.assert_frame_equal(res_once, res_twice)


def test_normalize_account_names_empty_dataframe():
    """Test 12: Empty DataFrame returns empty copy."""
    df = pd.DataFrame(columns=["account_head"])
    res = normalize_account_names(df)
    assert res.empty


def test_normalize_account_names_missing_required_column():
    """Test 13: Missing required 'account_head' column raises ValueError."""
    df = pd.DataFrame({"amount": [100]})
    with pytest.raises(ValueError, match="missing required column: 'account_head'"):
        normalize_account_names(df)


def test_normalize_account_names_invalid_input_type():
    """Test 14: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        normalize_account_names("not a dataframe")


def test_integration_vendor_baseline():
    """Test 15: Varied textual spellings group into a single vendor baseline."""
    df = pd.DataFrame({
        "account_head": ["Bank", "Bank", "Bank", "Bank"],
        "counterparty_name": ["ABC LTD", "abc ltd", "ABC LTD.", "ABC   LTD"],
        "amount": [1000.0, 2000.0, 3000.0, 4000.0],
    })

    res = normalize_account_names(df)

    # Grouping by counterparty_name now produces exactly 1 group
    grouped = res.groupby("counterparty_name").agg(
        txn_count=("amount", "count"),
        total_amount=("amount", "sum"),
        mean_amount=("amount", "mean"),
    )

    assert len(grouped) == 1
    assert "ABC LTD" in grouped.index
    assert grouped.loc["ABC LTD", "txn_count"] == 4
    assert grouped.loc["ABC LTD", "total_amount"] == 10000.0
    assert grouped.loc["ABC LTD", "mean_amount"] == 2500.0


def test_integration_account_pair_frequency():
    """Test 16: Account pairs across varied casings aggregate into one relationship."""
    df = pd.DataFrame({
        "account_head": ["Bank", "bank", "BANK"],
        "counterparty_name": ["ABC LTD", "abc ltd", "ABC LTD."],
    })

    res = normalize_account_names(df)

    # Account pair frequency calculation
    pairs = res.groupby(["account_head", "counterparty_name"]).size()

    assert len(pairs) == 1
    assert pairs.loc[("BANK", "ABC LTD")] == 3


def test_integration_duplicate_detection():
    """Test 17: Near-duplicate transactions with casing differences match exactly."""
    df = pd.DataFrame({
        "transaction_id": ["TX1", "TX2"],
        "account_head": ["HDFC Bank", "hdfc bank"],
        "counterparty_name": ["Vendor Corp.", "VENDOR CORP"],
        "amount": [25000.0, 25000.0],
    })

    res = normalize_account_names(df)

    # Duplicate check on (account_head, counterparty_name, amount)
    duplicates = res.duplicated(subset=["account_head", "counterparty_name", "amount"], keep=False)

    assert duplicates.all()


def test_integration_full_pipeline(tmp_path: Path):
    """Test 18: Full pipeline: CSV -> load -> map -> dates -> amounts -> accounts."""
    file_path = tmp_path / "journal.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'J01,01/04/2025,"office supplies a/c.","stationery mart pvt. ltd.","₹15,000",Dr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_final = normalize_account_names(df_amounted)

    assert df_final.iloc[0]["account_head"] == "OFFICE SUPPLIES A/C"
    assert df_final.iloc[0]["counterparty_name"] == "STATIONERY MART PVT LTD"
    assert df_final.iloc[0]["amount"] == 15000.0
    assert df_final.iloc[0]["debit_credit"] == "Dr"
    assert df_final.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")

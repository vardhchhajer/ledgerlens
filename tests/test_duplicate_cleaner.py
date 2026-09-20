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
    generate_ingestion_report,
    handle_missing_values,
    remove_exact_duplicates,
)


def _create_sample_df() -> pd.DataFrame:
    """Helper to create a standard sample DataFrame."""
    return pd.DataFrame({
        "transaction_id": ["TX001", "TX002", "TX003"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03"]),
        "account_head": ["BANK ACCOUNT", "SALES ACCOUNT", "RENT EXPENSE"],
        "amount": [10000.0, 25000.0, 5000.0],
        "debit_credit": ["Dr", "Cr", "Dr"],
        "counterparty_name": ["ABC LTD", "XYZ CORP", "Unknown"],
        "currency": ["INR", "INR", "INR"],
    })


def test_remove_exact_duplicates_no_duplicates():
    """Test 1: Dataset with no duplicates returns all rows unchanged."""
    df = _create_sample_df()
    res = remove_exact_duplicates(df)

    assert len(res) == 3
    pd.testing.assert_frame_equal(df, res)


def test_remove_exact_duplicates_one_duplicate():
    """Test 2: Single duplicated row is removed, keeping the first occurrence."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX001", "TX002"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-01", "2025-04-02"]),
        "account_head": ["Bank", "Bank", "Sales"],
        "amount": [10000.0, 10000.0, 20000.0],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 2
    assert list(res["transaction_id"]) == ["TX001", "TX002"]


def test_remove_exact_duplicates_multiple_duplicate_groups():
    """Test 3: Multiple groups of duplicate rows are correctly collapsed."""
    df = pd.DataFrame({
        "transaction_id": ["T1", "T1", "T2", "T2", "T2", "T3"],
        "amount": [100.0, 100.0, 200.0, 200.0, 200.0, 300.0],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 3
    assert list(res["transaction_id"]) == ["T1", "T2", "T3"]
    assert list(res["amount"]) == [100.0, 200.0, 300.0]


def test_remove_exact_duplicates_separated_by_other_rows():
    """Test 4: Non-contiguous duplicates preserve first occurrence position."""
    df = pd.DataFrame({
        "transaction_id": ["A", "B", "C", "A", "D", "B"],
        "amount": [1, 2, 3, 1, 4, 2],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 4
    assert list(res["transaction_id"]) == ["A", "B", "C", "D"]


def test_remove_exact_duplicates_same_transaction_id_different_content():
    """Test 5: Mandatory test: Same transaction_id with different amounts are NOT duplicates."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX001"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-01"]),
        "account_head": ["Bank", "Bank"],
        "amount": [10000.0, 12000.0],  # Different amounts!
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 2
    assert list(res["amount"]) == [10000.0, 12000.0]


def test_remove_exact_duplicates_suspicious_near_duplicates_retained():
    """Test 6: Member 2 boundary: Identical amount and party, different ID/date are preserved."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX002"],
        "entry_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
        "account_head": ["Rent", "Rent"],
        "amount": [25000.0, 25000.0],
        "counterparty_name": ["Landlord Ltd", "Landlord Ltd"],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 2  # Must NOT be deleted; Member 2 needs them!


def test_remove_exact_duplicates_missing_values_equality():
    """Test 7: Rows with matching nulls across all fields are deduplicated."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX001"],
        "narration": [None, None],
        "reference_no": [np.nan, np.nan],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 1


def test_remove_exact_duplicates_empty_dataframe_no_columns():
    """Test 8: 0x0 empty DataFrame returns empty DataFrame."""
    df = pd.DataFrame()
    res = remove_exact_duplicates(df)
    assert res.empty


def test_remove_exact_duplicates_empty_dataframe_with_columns():
    """Test 9: 0xN empty DataFrame returns empty DataFrame with intact schema."""
    df = pd.DataFrame(columns=["transaction_id", "amount"])
    res = remove_exact_duplicates(df)
    assert res.empty
    assert list(res.columns) == ["transaction_id", "amount"]


def test_remove_exact_duplicates_one_row():
    """Test 10: Single row DataFrame survives unchanged."""
    df = pd.DataFrame({"transaction_id": ["TX001"], "amount": [100.0]})
    res = remove_exact_duplicates(df)
    assert len(res) == 1


def test_remove_exact_duplicates_all_rows_duplicated():
    """Test 11: 4 identical rows reduce to 1 row."""
    df = pd.DataFrame({
        "transaction_id": ["TX001"] * 4,
        "amount": [5000.0] * 4,
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 1
    assert res.iloc[0]["transaction_id"] == "TX001"


def test_remove_exact_duplicates_preserves_all_columns():
    """Test 12: Preserves all canonical and extra unmapped columns."""
    df = _create_sample_df()
    df["cost_center"] = ["North", "South", "North"]
    df["internal_memo"] = ["A", "B", "C"]

    res = remove_exact_duplicates(df)

    assert "cost_center" in res.columns
    assert "internal_memo" in res.columns
    assert len(res.columns) == len(df.columns)


def test_remove_exact_duplicates_preserves_dtypes():
    """Test 13: Data types are strictly preserved."""
    df = _create_sample_df()
    res = remove_exact_duplicates(df)

    assert pd.api.types.is_float_dtype(res["amount"])
    assert pd.api.types.is_datetime64_any_dtype(res["entry_date"])


def test_remove_exact_duplicates_preserves_row_order():
    """Test 14: Surviving rows maintain their relative sequence."""
    df = pd.DataFrame({
        "transaction_id": ["TX003", "TX001", "TX002", "TX001", "TX004"],
        "amount": [300, 100, 200, 100, 400],
    })

    res = remove_exact_duplicates(df)

    assert list(res["transaction_id"]) == ["TX003", "TX001", "TX002", "TX004"]


def test_remove_exact_duplicates_non_mutation():
    """Test 15: Input DataFrame is completely unmodified."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX001"],
        "amount": [100.0, 100.0],
    })
    before = df.copy(deep=True)

    remove_exact_duplicates(df)

    pd.testing.assert_frame_equal(df, before)


def test_remove_exact_duplicates_index_reset():
    """Test 16: Index is reset to continuous 0..N."""
    df = pd.DataFrame({
        "transaction_id": ["A", "A", "B"],
        "amount": [1, 1, 2],
    })

    res = remove_exact_duplicates(df)

    assert list(res.index) == [0, 1]


def test_remove_exact_duplicates_floating_point_near_duplicates():
    """Test 17: Near amounts (e.g. differing by 1 paisa) are NOT duplicates."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX001"],
        "amount": [25000.0, 25000.01],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 2


def test_remove_exact_duplicates_string_differences():
    """Test 18: Different narration strings prevent duplicate elimination."""
    df = pd.DataFrame({
        "transaction_id": ["TX001", "TX001"],
        "amount": [1000.0, 1000.0],
        "narration": ["Invoice 101", "Invoice 102"],
    })

    res = remove_exact_duplicates(df)

    assert len(res) == 2


def test_remove_exact_duplicates_invalid_input_type():
    """Test 19: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        remove_exact_duplicates("invalid")


def test_remove_exact_duplicates_idempotence():
    """Test 20: Deduplicating twice produces identical results."""
    df = pd.DataFrame({
        "transaction_id": ["A", "A", "B", "C", "B"],
        "amount": [1, 1, 2, 3, 2],
    })

    res1 = remove_exact_duplicates(df)
    res2 = remove_exact_duplicates(res1)

    pd.testing.assert_frame_equal(res1, res2)


def test_integration_pipeline_csv(tmp_path: Path):
    """Test 21: Full pipeline CSV through remove_exact_duplicates."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'T1,01/04/2025,Bank,ABC,"₹10,000",Dr\n'
        'T1,01/04/2025,Bank,ABC,"₹10,000",Dr\n'  # Exact duplicate of T1
        'T2,02/04/2025,Sales,XYZ,"₹20,000",Cr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    is_valid, _ = validate_schema(df_norm)
    assert is_valid is True
    report = generate_ingestion_report(df_norm)
    assert report["total_rows"] == 3

    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    assert len(df_deduped) == 2
    assert list(df_deduped["transaction_id"]) == ["T1", "T2"]


def test_integration_pipeline_excel(tmp_path: Path):
    """Test 22: Full pipeline Excel through remove_exact_duplicates."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1", "E1", "E2"],
        "Date": ["2025-05-01", "2025-05-01", "2025-05-02"],
        "Account": ["Vendor", "Vendor", "Vendor"],
        "Amount": ["15,000", "15,000", "25,000"],
        "Dr/Cr": ["Dr", "Dr", "Dr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    assert len(df_deduped) == 2
    assert list(df_deduped["transaction_id"]) == ["E1", "E2"]


def test_integration_pipeline_tally(tmp_path: Path):
    """Test 23: Full pipeline Tally XML through remove_exact_duplicates."""
    file_path = tmp_path / "tally.xml"
    file_path.write_text(
        "<ENVELOPE><BODY><VOUCHER VCHTYPE='Payment'>"
        "<DATE>20250401</DATE>"
        "<VOUCHERNUMBER>V100</VOUCHERNUMBER>"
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

    assert len(df_deduped) == 1
    assert df_deduped.iloc[0]["transaction_id"] == "V100"

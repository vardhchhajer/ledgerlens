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
    compute_vendor_baseline,
)


def test_compute_vendor_baseline_basic_aggregation():
    """Test 1: Accurately calculates count, mean, median, and sample std for multiple vendors."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "ABC LTD", "ABC LTD", "XYZ CORP", "XYZ CORP"],
        "amount": [10.0, 20.0, 30.0, 100.0, 200.0],
    })

    baseline = compute_vendor_baseline(df)

    assert len(baseline) == 2
    assert list(baseline.columns) == [
        "counterparty_name",
        "transaction_count",
        "mean_amount",
        "median_amount",
        "std_amount",
    ]

    abc_row = baseline[baseline["counterparty_name"] == "ABC LTD"].iloc[0]
    assert abc_row["transaction_count"] == 3
    assert abc_row["mean_amount"] == 20.0
    assert abc_row["median_amount"] == 20.0
    assert abc_row["std_amount"] == pytest.approx(10.0)

    xyz_row = baseline[baseline["counterparty_name"] == "XYZ CORP"].iloc[0]
    assert xyz_row["transaction_count"] == 2
    assert xyz_row["mean_amount"] == 150.0
    assert xyz_row["median_amount"] == 150.0
    assert xyz_row["std_amount"] == pytest.approx(70.710678, rel=1e-4)


def test_compute_vendor_baseline_single_transaction():
    """Test 2: Single-transaction vendor has count=1, std=NaN, matching mean and median."""
    df = pd.DataFrame({
        "counterparty_name": ["SOLO SUPPLIER"],
        "amount": [5000.0],
    })

    baseline = compute_vendor_baseline(df)

    assert len(baseline) == 1
    row = baseline.iloc[0]
    assert row["counterparty_name"] == "SOLO SUPPLIER"
    assert row["transaction_count"] == 1
    assert row["mean_amount"] == 5000.0
    assert row["median_amount"] == 5000.0
    assert pd.isna(row["std_amount"])  # ddof=1 produces NaN for N=1


def test_compute_vendor_baseline_excludes_unknown():
    """Test 3: 'Unknown', empty, and null counterparties are excluded from the baseline."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "Unknown", None, "", "ABC LTD"],
        "amount": [1000.0, 500.0, 600.0, 700.0, 2000.0],
    })

    baseline = compute_vendor_baseline(df)

    assert len(baseline) == 1
    assert baseline.iloc[0]["counterparty_name"] == "ABC LTD"
    assert baseline.iloc[0]["transaction_count"] == 2
    assert "Unknown" not in baseline["counterparty_name"].values


def test_compute_vendor_baseline_zero_amounts_included():
    """Test 4: Valid zero amounts are included in count and central tendency metrics."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "ABC LTD"],
        "amount": [0.0, 100.0],
    })

    baseline = compute_vendor_baseline(df)

    assert len(baseline) == 1
    row = baseline.iloc[0]
    assert row["transaction_count"] == 2
    assert row["mean_amount"] == 50.0
    assert row["median_amount"] == 50.0


def test_compute_vendor_baseline_extreme_outlier_retained():
    """Test 5: Extreme outliers are retained; median resists skew while mean reflects it."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "ABC LTD", "ABC LTD", "ABC LTD"],
        "amount": [10000.0, 10000.0, 10000.0, 1000000.0],
    })

    baseline = compute_vendor_baseline(df)

    row = baseline.iloc[0]
    assert row["transaction_count"] == 4
    assert row["mean_amount"] == 257500.0
    assert row["median_amount"] == 10000.0  # Resistant to outlier


def test_compute_vendor_baseline_normalized_names_integration():
    """Test 6: Works seamlessly with normalized names produced by Function 8."""
    df = pd.DataFrame({
        "account_head": ["Expenses", "Expenses", "Expenses"],
        "counterparty_name": ["  abc ltd.  ", "ABC LTD", "abc   ltd"],
        "amount": [100.0, 200.0, 300.0],
    })
    df_norm = normalize_account_names(df)

    baseline = compute_vendor_baseline(df_norm)

    assert len(baseline) == 1
    assert baseline.iloc[0]["counterparty_name"] == "ABC LTD"
    assert baseline.iloc[0]["transaction_count"] == 3


def test_compute_vendor_baseline_empty_dataframe():
    """Test 7: Empty DataFrame returns empty DataFrame with 5 canonical baseline columns."""
    df = pd.DataFrame()
    with pytest.raises(ValueError):
        compute_vendor_baseline(df)

    df_with_cols = pd.DataFrame(columns=["counterparty_name", "amount"])
    baseline = compute_vendor_baseline(df_with_cols)

    assert baseline.empty
    assert list(baseline.columns) == [
        "counterparty_name",
        "transaction_count",
        "mean_amount",
        "median_amount",
        "std_amount",
    ]


def test_compute_vendor_baseline_all_unknown():
    """Test 8: If all rows have 'Unknown' counterparty, returns empty baseline DataFrame."""
    df = pd.DataFrame({
        "counterparty_name": ["Unknown", "Unknown"],
        "amount": [100.0, 200.0],
    })

    baseline = compute_vendor_baseline(df)
    assert baseline.empty
    assert len(baseline.columns) == 5


def test_compute_vendor_baseline_missing_required_column():
    """Test 9: Missing counterparty_name or amount raises ValueError."""
    df = pd.DataFrame({"amount": [100.0]})
    with pytest.raises(ValueError, match="missing required column: 'counterparty_name'"):
        compute_vendor_baseline(df)

    df2 = pd.DataFrame({"counterparty_name": ["ABC"]})
    with pytest.raises(ValueError, match="missing required column: 'amount'"):
        compute_vendor_baseline(df2)


def test_compute_vendor_baseline_invalid_input_type():
    """Test 10: Non-DataFrame input raises TypeError."""
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        compute_vendor_baseline("invalid")


def test_compute_vendor_baseline_dtypes():
    """Test 11: Output dtypes match technical specifications."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "ABC LTD"],
        "amount": [100.0, 200.0],
    })

    baseline = compute_vendor_baseline(df)

    assert pd.api.types.is_integer_dtype(baseline["transaction_count"])
    assert pd.api.types.is_float_dtype(baseline["mean_amount"])
    assert pd.api.types.is_float_dtype(baseline["median_amount"])
    assert pd.api.types.is_float_dtype(baseline["std_amount"])


def test_compute_vendor_baseline_deterministic_sorting():
    """Test 12: Output rows are deterministically sorted alphabetically by counterparty_name."""
    df = pd.DataFrame({
        "counterparty_name": ["ZETA CORP", "ALPHA LTD", "BETA INC"],
        "amount": [100.0, 200.0, 300.0],
    })

    baseline = compute_vendor_baseline(df)

    assert list(baseline["counterparty_name"]) == ["ALPHA LTD", "BETA INC", "ZETA CORP"]


def test_compute_vendor_baseline_non_mutation():
    """Test 13: Input DataFrame is completely unmodified."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "XYZ CORP"],
        "amount": [100.0, 200.0],
    })
    before = df.copy(deep=True)

    compute_vendor_baseline(df)

    pd.testing.assert_frame_equal(df, before)


def test_compute_vendor_baseline_idempotence():
    """Test 14: Repeated execution on the same DataFrame yields identical baseline tables."""
    df = pd.DataFrame({
        "counterparty_name": ["ABC LTD", "XYZ CORP", "ABC LTD"],
        "amount": [100.0, 200.0, 300.0],
    })

    b1 = compute_vendor_baseline(df)
    b2 = compute_vendor_baseline(df)

    pd.testing.assert_frame_equal(b1, b2)


def test_compute_vendor_baseline_downstream_merge():
    """Test 15: Merging baseline onto transactions produces expected feature enrichment."""
    transactions = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "counterparty_name": ["ABC LTD", "ABC LTD", "Unknown"],
        "amount": [10000.0, 20000.0, 500.0],
    })

    baseline = compute_vendor_baseline(transactions)

    merged = transactions.merge(baseline, on="counterparty_name", how="left")

    assert len(merged) == 3
    assert merged.iloc[0]["mean_amount"] == 15000.0
    assert merged.iloc[1]["mean_amount"] == 15000.0
    # 'Unknown' row receives NaN for vendor baseline, handled neutrally downstream
    assert pd.isna(merged.iloc[2]["mean_amount"])


def test_integration_pipeline_csv(tmp_path: Path):
    """Test 16: Complete pipeline from CSV through compute_vendor_baseline."""
    file_path = tmp_path / "ledger.csv"
    file_path.write_text(
        'Txn ID,Date,Ledger,Party,Amount,Dr/Cr\n'
        'T1,01/04/2025,Bank,"stationery mart pvt. ltd.","₹10,000",Dr\n'
        'T2,02/04/2025,Bank,"stationery mart pvt ltd","₹12,000",Dr\n'
        'T3,03/04/2025,Sales,"office client ltd.","₹50,000",Cr\n',
        encoding="utf-8"
    )

    df_raw = load_csv(file_path)
    df_mapped = map_columns_to_schema(df_raw, "csv")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    is_valid, _ = validate_schema(df_norm)
    assert is_valid is True
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    baseline = compute_vendor_baseline(df_deduped)

    assert len(baseline) == 2
    mart_row = baseline[baseline["counterparty_name"] == "STATIONERY MART PVT LTD"].iloc[0]
    assert mart_row["transaction_count"] == 2
    assert mart_row["mean_amount"] == 11000.0


def test_integration_pipeline_excel(tmp_path: Path):
    """Test 17: Complete pipeline from Excel through compute_vendor_baseline."""
    file_path = tmp_path / "ledger.xlsx"
    pd.DataFrame({
        "Transaction ID": ["E1", "E2"],
        "Date": ["2025-05-01", "2025-05-02"],
        "Account": ["Office Supplies", "Office Supplies"],
        "Vendor": ["Vendor A", "Vendor A"],
        "Amount": ["15,000", "25,000"],
        "Dr/Cr": ["Dr", "Dr"],
    }).to_excel(file_path, index=False)

    df_raw = load_excel(file_path)
    df_mapped = map_columns_to_schema(df_raw, "excel")
    df_dated = standardize_dates(df_mapped)
    df_amounted = standardize_amounts(df_dated)
    df_norm = normalize_account_names(df_amounted)
    df_clean = handle_missing_values(df_norm)
    df_deduped = remove_exact_duplicates(df_clean)

    baseline = compute_vendor_baseline(df_deduped)
    assert len(baseline) == 1
    assert baseline.iloc[0]["counterparty_name"] == "VENDOR A"
    assert baseline.iloc[0]["mean_amount"] == 20000.0


def test_integration_pipeline_tally(tmp_path: Path):
    """Test 18: Complete pipeline from Tally XML through compute_vendor_baseline."""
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

    baseline = compute_vendor_baseline(df_deduped)
    assert len(baseline) == 1
    assert baseline.iloc[0]["counterparty_name"] == "TECH SUPPLIER LTD"
    assert baseline.iloc[0]["mean_amount"] == 25000.0

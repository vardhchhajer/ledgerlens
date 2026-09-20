"""Regression coverage for the merged audit platform."""
import pandas as pd

from backend.app.detectors.duplicates import DuplicateDetector
from backend.app.detectors.pattern_detectors import (
    BackdatedEntryDetector,
    GSTMismatchDetector,
    MonthEndSpikeDetector,
    RoundTripDetector,
)
from backend.app.ingestion.loaders import map_columns_to_schema, standardize_amounts
from backend.app.scoring.explainer import generate_ml_explanation


def test_currency_parentheses_amount_is_preserved():
    result = standardize_amounts(pd.DataFrame({"amount": ["₹(25,000)"], "debit_credit": [None]}))
    assert result.loc[0, "amount"] == 25000.0
    assert result.loc[0, "debit_credit"] == "Dr"
    assert result.loc[0, "currency"] == "INR"


def test_debit_credit_columns_are_collapsed_without_mapping_collision():
    result = map_columns_to_schema(
        pd.DataFrame({"Txn ID": ["T1", "T2"], "Debit Amount": [100, None], "Credit Amount": [None, 200]}),
        "csv",
    )
    assert list(result["amount"]) == [100, 200]
    assert list(result["debit_credit"]) == ["Dr", "Cr"]


def test_duplicate_detector_handles_same_amount_cluster_and_preserves_row_count():
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "entry_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-03-01"]),
        "counterparty_name": ["Vendor", "Vendor", "Vendor"],
        "amount": [1000.0, 1000.0, 1000.0],
    })
    result = DuplicateDetector().detect(df)
    assert len(result) == 3
    assert result[0].is_flagged and result[1].is_flagged
    assert not result[2].is_flagged


def test_explanation_guardrail_is_case_insensitive_and_does_not_leak_nan():
    text = generate_ml_explanation(
        {"transaction_id": "T1", "features": [{"feature_name": "amount", "feature_value": 1, "anomaly_contribution": 1}]},
        pd.Series({"counterparty_name": float("nan"), "account_head": float("nan"), "amount": float("nan")}),
    )
    assert "nan" not in text.lower()
    assert all(word not in text.lower() for word in ("fraud", "criminal", "theft"))


def test_contextual_detectors_cover_round_trip_backdating_gst_and_month_end():
    df = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4", "T5"],
        "entry_date": pd.to_datetime(["2025-01-10", "2025-01-12", "2025-01-31", "2025-01-05", "2025-01-31"]),
        "posting_timestamp": pd.to_datetime(["2025-01-10", "2025-01-12", "2025-01-31", "2025-01-20", "2025-01-31"]),
        "counterparty_name": ["P", "P", "P", "P", "P"],
        "account_head": ["A", "A", "A", "A", "A"],
        "amount": [1000.0, 1000.0, 100.0, 200.0, 10000.0],
        "debit_credit": ["Dr", "Cr", "Dr", "Dr", "Dr"],
        "taxable_amount": [1000.0, 1000.0, 100.0, 200.0, 10000.0],
        "gst_amount": [180.0, 180.0, 18.0, 1.0, 1800.0],
        "gst_rate": [18.0, 18.0, 18.0, 18.0, 18.0],
    })
    assert any(r.is_flagged for r in RoundTripDetector().detect(df))
    assert BackdatedEntryDetector().detect(df)[3].is_flagged
    assert GSTMismatchDetector().detect(df)[3].is_flagged
    assert MonthEndSpikeDetector(minimum_history=3).detect(df)[4].is_flagged

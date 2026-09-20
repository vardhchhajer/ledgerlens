"""
Unit and integration tests for Function 26 (run_analysis Master Orchestrator).
"""
import pandas as pd
import pytest

from backend.app.models.schemas import AnalysisResult
from backend.app.processing.analysis_orchestrator import run_analysis
from backend.app.storage.session_store import (
    create_session,
    get_session_status,
    load_results,
    reset_session_store,
    save_dataframe,
)


@pytest.fixture(autouse=True)
def clean_store():
    reset_session_store()
    yield
    reset_session_store()


def _create_test_session_df() -> pd.DataFrame:
    """Create a realistic canonical cleaned dataset for orchestration testing."""
    records = []
    # 25 normal transactions
    for i in range(25):
        records.append({
            "transaction_id": f"TX_{i:03d}",
            "entry_date": "2025-04-10",
            "account_head": "Stationery & Supplies",
            "counterparty_name": "Standard Office Depot",
            "amount": 1000.0 + (i * 20.0),
            "debit_credit": "Dr",
        })

    # Add an extreme anomaly (amount spike)
    records.append({
        "transaction_id": "TX_ANOMALY_SPIKE",
        "entry_date": "2025-04-15",
        "account_head": "Stationery & Supplies",
        "counterparty_name": "Standard Office Depot",
        "amount": 500000.0,
        "debit_credit": "Dr",
    })

    # Add duplicate transactions
    records.append({
        "transaction_id": "TX_DUP_1",
        "entry_date": "2025-04-20",
        "account_head": "Consulting Fees",
        "counterparty_name": "Apex Advisory",
        "amount": 25000.0,
        "debit_credit": "Dr",
    })
    records.append({
        "transaction_id": "TX_DUP_2",
        "entry_date": "2025-04-21",
        "account_head": "Consulting Fees",
        "counterparty_name": "Apex Advisory",
        "amount": 25000.0,
        "debit_credit": "Dr",
    })

    return pd.DataFrame(records)


def test_run_analysis_end_to_end_flow():
    """Test 1: Full analysis orchestration runs, persists results, and returns canonical schema."""
    session_id = create_session({"source_file": "audit_ledger.csv"})
    df = _create_test_session_df()
    save_dataframe(session_id, df)

    result = run_analysis(session_id)

    # 1. Result type & session status
    assert isinstance(result, AnalysisResult)
    assert result.session_id == session_id
    assert get_session_status(session_id) == "completed"

    # 2. Transaction identity and row counts
    assert result.total_transactions == len(df)
    assert len(result.results) == len(df)
    result_ids = [r["transaction_id"] for r in result.results]
    assert result_ids == list(df["transaction_id"])

    # 3. Metric mathematical consistency
    s = result.summary
    assert s["total_transactions"] == len(df)
    assert s["high_risk_count"] + s["medium_risk_count"] + s["low_risk_count"] == s["total_transactions"]
    assert s["flagged_transactions"] == s["high_risk_count"] + s["medium_risk_count"]

    # 4. Outlier detection check
    spike_res = next(r for r in result.results if r["transaction_id"] == "TX_ANOMALY_SPIKE")
    assert spike_res["risk_tier"] in ("HIGH", "MEDIUM")
    assert spike_res["composite_score"] >= 0.40
    assert "ml_explanation" in spike_res
    assert len(spike_res["ml_explanation"]) > 20

    # 5. Duplicate detection check
    dup1_res = next(r for r in result.results if r["transaction_id"] == "TX_DUP_1")
    dup2_res = next(r for r in result.results if r["transaction_id"] == "TX_DUP_2")
    assert dup1_res["duplicate_flagged"] is True
    assert dup2_res["duplicate_flagged"] is True

    # 6. Results persistence verification
    stored_results = load_results(session_id)
    assert len(stored_results) == len(df)
    assert "composite_score" in stored_results.columns


def test_run_analysis_missing_session_raises():
    """Test 2: Non-existent session raises KeyError."""
    with pytest.raises(KeyError, match="not found"):
        run_analysis("unknown_session_xyz")


def test_run_analysis_empty_dataframe_raises():
    """Test 3: Empty DataFrame raises ValueError and sets status to failed."""
    session_id = create_session()
    empty_df = pd.DataFrame(columns=[
        "transaction_id", "entry_date", "account_head",
        "counterparty_name", "amount", "debit_credit",
    ])
    save_dataframe(session_id, empty_df)

    with pytest.raises(ValueError, match="empty DataFrame"):
        run_analysis(session_id)

    assert get_session_status(session_id) == "failed"

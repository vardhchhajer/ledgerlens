"""Comprehensive API route and integration tests for FastAPI application (Functions 20, 27–31).
"""

import io
from fastapi.testclient import TestClient
import pytest

from backend.app.main import create_app
from backend.app.storage.session_store import clear_store


@pytest.fixture
def client():
    """Provides a fresh FastAPI test client."""
    clear_store()
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
    clear_store()


@pytest.fixture
def sample_csv_content():
    """Generates a valid CSV ledger with normal and unusual entries."""
    rows = [
        "transaction_id,Date,account,counterparty,Amount,Dr/Cr,narration",
    ]
    # Normal rows
    for i in range(25):
        rows.append(f"TX_{i:03d},2025-03-15,Office Supplies,Stationery Depot,{100.0 + i * 5:.2f},Dr,Paper supplies")

    # High amount anomaly
    rows.append("TX_SPIKE,2025-03-31,Office Supplies,Stationery Depot,75000.00,Dr,Extraordinary purchase")
    # Duplicate pair
    rows.append("TX_DUP1,2025-03-20,Consulting Fees,Apex Partners,15000.00,Dr,Legal review")
    rows.append("TX_DUP2,2025-03-21,Consulting Fees,Apex Partners,15000.00,Dr,Legal review")

    return "\n".join(rows).encode("utf-8")


def test_health_check(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_root_endpoint(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "version" in res.json()


def test_upload_file_valid_csv(client, sample_csv_content):
    files = {"file": ("audit_ledger.csv", io.BytesIO(sample_csv_content), "text/csv")}
    res = client.post("/api/upload", files=files)

    assert res.status_code == 201
    data = res.json()
    assert "session_id" in data
    assert data["source_format"] == "csv"
    assert data["row_count"] >= 27
    assert data["status"] == "ready"


def test_upload_file_unsupported_format(client):
    files = {"file": ("document.pdf", io.BytesIO(b"%PDF-1.4..."), "application/pdf")}
    res = client.post("/api/upload", files=files)
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_get_upload_status(client, sample_csv_content):
    files = {"file": ("audit_ledger.csv", io.BytesIO(sample_csv_content), "text/csv")}
    upload_res = client.post("/api/upload", files=files)
    session_id = upload_res.json()["session_id"]

    status_res = client.get(f"/api/status/{session_id}")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "ready"


def test_get_upload_status_unknown_session(client):
    res = client.get("/api/status/non-existent-session")
    assert res.status_code == 404


def test_end_to_end_analysis_flow(client, sample_csv_content):
    # 1. Upload
    files = {"file": ("audit_ledger.csv", io.BytesIO(sample_csv_content), "text/csv")}
    upload_res = client.post("/api/upload", files=files)
    assert upload_res.status_code == 201
    session_id = upload_res.json()["session_id"]

    # 2. Trigger Analysis
    analysis_res = client.post(f"/api/analysis/{session_id}")
    assert analysis_res.status_code == 200
    analysis_data = analysis_res.json()
    assert analysis_data["session_id"] == session_id
    assert analysis_data["total_transactions"] >= 27
    assert analysis_data["flagged_transactions"] >= 1

    # 3. Retrieve Summary Stats
    summary_res = client.get(f"/api/summary/{session_id}")
    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert summary["total_transactions"] == analysis_data["total_transactions"]
    assert summary["high_risk_count"] + summary["medium_risk_count"] + summary["low_risk_count"] == summary["total_transactions"]

    # 4. Query Results with Filters
    results_res = client.get(f"/api/results/{session_id}?limit=50")
    assert results_res.status_code == 200
    results_data = results_res.json()
    assert len(results_data["results"]) > 0

    # Test risk_tier filter
    high_res = client.get(f"/api/results/{session_id}?risk_tier=HIGH")
    assert high_res.status_code == 200
    for row in high_res.json()["results"]:
        assert row["risk_tier"] == "HIGH"

    # 5. Transaction Detail Drilldown
    detail_res = client.get(f"/api/transactions/{session_id}/TX_SPIKE")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["transaction"]["transaction_id"] == "TX_SPIKE"
    assert "detections" in detail
    assert "risk" in detail
    assert "ml_explanation" in detail
    assert len(detail["ml_explanation"]) > 10


def test_transaction_detail_unknown_id(client, sample_csv_content):
    files = {"file": ("audit_ledger.csv", io.BytesIO(sample_csv_content), "text/csv")}
    upload_res = client.post("/api/upload", files=files)
    session_id = upload_res.json()["session_id"]
    client.post(f"/api/analysis/{session_id}")

    res = client.get(f"/api/transactions/{session_id}/UNKNOWN_ID")
    assert res.status_code == 404

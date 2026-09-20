"""
Comprehensive QA Test Suite for FastAPI Application & Endpoints (Functions 20, 27–31)
====================================================================================
Agent 8: FastAPI Application & Endpoints QA

Functions Under Test:
- Function 20: create_app()
- Function 27: upload_file (POST /api/upload)
- Function 28: get_upload_status (GET /api/status/{session_id})
- Function 29: get_results (GET /api/results/{session_id})
- Function 30: get_summary_stats (GET /api/summary/{session_id})
- Function 31: get_transaction_detail (GET /api/transactions/{session_id}/{transaction_id})

Verification Requirements:
1. App instantiation, OpenAPI docs generation (/docs, /redoc, /openapi.json), /health and / endpoints.
2. Full API lifecycle: Upload ledger -> check status -> run analysis -> query results -> get summary -> drill down on transaction.
3. Filtering on GET /api/results: risk_tier=HIGH/MEDIUM/LOW, detector=isolation_forest/duplicate/benford, account_head, pagination (limit & offset).
4. HTTP status codes: 201 for upload, 200 for queries, 400 for malformed input, 404 for unknown session/transaction, 422 for unprocessable entity.
5. JSON serialization safety (no numpy/pandas type serialization errors, pure Python types, json.dumps compatibility).
6. Multi-session isolation and concurrent session integrity.
"""

import io
import json
import math
from typing import Any, Dict, List
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from backend.app.main import create_app
from backend.app.storage.session_store import clear_store, reset_session_store


# ============================================================================
# TEST FIXTURES
# ============================================================================

@pytest.fixture(scope="module")
def app_instance():
    """Create and provide the application instance for testing."""
    return create_app()


@pytest.fixture(scope="module")
def client(app_instance):
    """Provides a module-scoped FastAPI TestClient."""
    clear_store()
    with TestClient(app_instance) as test_client:
        yield test_client
    clear_store()


@pytest.fixture(scope="module")
def sample_csv_bytes() -> bytes:
    """Generates a valid CSV ledger with normal and anomalous entries."""
    rows = [
        "transaction_id,Date,account,counterparty,Amount,Dr/Cr,narration",
    ]
    # 25 Normal transactions
    for i in range(25):
        rows.append(f"TX_{i:03d},2025-03-15,Office Supplies,Stationery Depot,{100.0 + i * 5:.2f},Dr,Paper supplies")

    # High amount anomaly
    rows.append("TX_SPIKE,2025-03-31,Office Supplies,Stationery Depot,75000.00,Dr,Extraordinary purchase")
    # Duplicate pair
    rows.append("TX_DUP1,2025-03-20,Consulting Fees,Apex Partners,15000.00,Dr,Legal review")
    rows.append("TX_DUP2,2025-03-21,Consulting Fees,Apex Partners,15000.00,Dr,Legal review")

    return "\n".join(rows).encode("utf-8")


@pytest.fixture(scope="module")
def analyzed_session_id(client, sample_csv_bytes) -> str:
    """
    Module-scoped fixture that uploads and analyzes a ledger once.
    Reused across filtering, summary, transaction detail, and serialization tests
    to keep test execution fast and deterministic.
    """
    files = {"file": ("audit_ledger.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
    upload_res = client.post("/api/upload", files=files)
    assert upload_res.status_code == 201, f"Upload failed: {upload_res.text}"
    sid = upload_res.json()["session_id"]

    analysis_res = client.post(f"/api/analysis/{sid}")
    assert analysis_res.status_code == 200, f"Analysis failed: {analysis_res.text}"
    return sid


# ============================================================================
# 1. FUNCTION 20: APPLICATION INSTANTIATION & DOCUMENTATION ENDPOINTS
# ============================================================================

class TestAppInstantiationAndDocs:
    """Verifies Function 20 (create_app), OpenAPI schemas, and system routes."""

    def test_create_app_metadata(self, app_instance):
        """create_app creates FastAPI instance with correct title, version, and description."""
        assert app_instance.title == "AI-Powered Financial Audit Anomaly Detection Platform"
        assert app_instance.version == "1.0.0"
        assert "audit assistant" in app_instance.description.lower()

    def test_cors_middleware_configured(self, app_instance):
        """Application has CORS middleware allowing origins and methods."""
        middleware_classes = [m.cls.__name__ for m in app_instance.user_middleware]
        assert "CORSMiddleware" in middleware_classes

    def test_openapi_schema_endpoint(self, client):
        """GET /openapi.json returns 200 and documents all platform endpoints."""
        res = client.get("/openapi.json")
        assert res.status_code == 200
        schema = res.json()
        assert "openapi" in schema
        assert "info" in schema
        assert schema["info"]["title"] == "AI-Powered Financial Audit Anomaly Detection Platform"

        paths = schema.get("paths", {})
        expected_paths = [
            "/health",
            "/",
            "/api/upload",
            "/api/status/{session_id}",
            "/api/analysis/{session_id}",
            "/api/analysis",
            "/api/results/{session_id}",
            "/api/summary/{session_id}",
            "/api/transactions/{session_id}/{transaction_id}",
        ]
        for p in expected_paths:
            assert p in paths, f"Expected endpoint route '{p}' missing from OpenAPI paths: {list(paths.keys())}"

    def test_swagger_docs_endpoint(self, client):
        """GET /docs returns 200 HTML content for interactive Swagger UI."""
        res = client.get("/docs")
        assert res.status_code == 200
        assert "text/html" in res.headers.get("content-type", "")

    def test_redoc_docs_endpoint(self, client):
        """GET /redoc returns 200 HTML content for ReDoc documentation."""
        res = client.get("/redoc")
        assert res.status_code == 200
        assert "text/html" in res.headers.get("content-type", "")

    def test_health_check_endpoint(self, client):
        """GET /health returns 200 and healthy service liveness status."""
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["service"] == "audit-anomaly-detection"

    def test_root_endpoint(self, client):
        """GET / returns 200 with platform metadata and documentation navigation."""
        res = client.get("/")
        assert res.status_code == 200
        data = res.json()
        assert data["version"] == "1.0.0"
        assert data["docs"] == "/docs"
        assert data["health"] == "/health"


# ============================================================================
# 2. FUNCTION 27: UPLOAD FILE ENDPOINT (POST /api/upload)
# ============================================================================

class TestUploadEndpoint:
    """Verifies Function 27: upload_file (POST /api/upload)."""

    def test_upload_valid_csv_returns_201(self, client, sample_csv_bytes):
        """Valid CSV ledger upload returns 201 Created with canonical session metadata."""
        files = {"file": ("audit_ledger.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        res = client.post("/api/upload", files=files)
        assert res.status_code == 201
        data = res.json()
        assert "session_id" in data
        assert len(data["session_id"]) == 32
        assert data["source_format"] == "csv"
        assert data["row_count"] >= 27
        assert data["status"] == "ready"
        assert isinstance(data["ingestion_summary"], dict)

    def test_upload_valid_excel_returns_201(self, client):
        """Valid Excel (.xlsx) workbook upload returns 201 Created."""
        excel_df = pd.DataFrame({
            "transaction_id": [f"TX_XLS_{i:03d}" for i in range(25)],
            "Date": ["2025-04-01"] * 25,
            "account": ["Office Supplies"] * 25,
            "counterparty": ["Acme Corp"] * 25,
            "Amount": [120.0 + i * 10 for i in range(25)],
            "Dr/Cr": ["Dr"] * 25,
            "narration": ["Consumables"] * 25,
        })
        buf = io.BytesIO()
        excel_df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)

        files = {
            "file": (
                "ledger.xlsx",
                buf,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        }
        res = client.post("/api/upload", files=files)
        assert res.status_code == 201
        data = res.json()
        assert data["source_format"] == "excel"
        assert data["row_count"] == 25
        assert data["status"] == "ready"

    def test_upload_valid_tally_xml_returns_201(self, client):
        """Valid Tally XML ledger upload returns 201 Created."""
        xml_content = """<?xml version="1.0" encoding="utf-8"?>
<ENVELOPE>
    <HEADER><TALLYREQUEST>Export Data</TALLYREQUEST></HEADER>
    <BODY>
        <IMPORTDATA>
            <REQUESTDATA>
                <TALLYMESSAGE xmlns:UDF="TallyUDF">
                    <VOUCHER VCHTYPE="Payment" ACTION="Create">
                        <DATE>20250401</DATE>
                        <VOUCHERTYPENAME>Payment</VOUCHERTYPENAME>
                        <VOUCHERNUMBER>V001</VOUCHERNUMBER>
                        <REFERENCE>REF-101</REFERENCE>
                        <PARTYLEDGERNAME>ABC Ltd</PARTYLEDGERNAME>
                        <NARRATION>Payment for office supplies</NARRATION>
                        <ALLLEDGERENTRIES.LIST>
                            <LEDGERNAME>Office Supplies</LEDGERNAME>
                            <ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE>
                            <AMOUNT>-10000.00</AMOUNT>
                        </ALLLEDGERENTRIES.LIST>
                        <ALLLEDGERENTRIES.LIST>
                            <LEDGERNAME>HDFC Bank</LEDGERNAME>
                            <ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE>
                            <AMOUNT>10000.00</AMOUNT>
                        </ALLLEDGERENTRIES.LIST>
                    </VOUCHER>
                </TALLYMESSAGE>
            </REQUESTDATA>
        </IMPORTDATA>
    </BODY>
</ENVELOPE>""".encode("utf-8")

        files = {"file": ("export.xml", io.BytesIO(xml_content), "application/xml")}
        res = client.post("/api/upload", files=files)
        assert res.status_code == 201
        data = res.json()
        assert data["source_format"] == "tally_xml"
        assert data["row_count"] == 2
        assert data["status"] == "ready"

    @pytest.mark.parametrize("bad_ext,mime", [
        ("ledger.pdf", "application/pdf"),
        ("script.exe", "application/octet-stream"),
    ])
    def test_upload_unsupported_format_returns_400(self, client, bad_ext, mime):
        """Unsupported file extensions return 400 Bad Request."""
        files = {"file": (bad_ext, io.BytesIO(b"dummy binary contents"), mime)}
        res = client.post("/api/upload", files=files)
        assert res.status_code == 400
        assert "Unsupported file format" in res.json()["detail"]

    def test_upload_missing_filename_or_unsupported_ext(self, client):
        """Upload without filename or with extensionless file is rejected with 400 or 422."""
        # Empty filename rejected by FastAPI multipart parser (422) or endpoint check (400)
        res_empty = client.post("/api/upload", files={"file": ("", io.BytesIO(b"some,csv,data"), "text/csv")})
        assert res_empty.status_code in (400, 422)

        # File without extension rejected by extension validator with 400 Bad Request
        res_no_ext = client.post("/api/upload", files={"file": ("ledger_no_ext", io.BytesIO(b"some,csv,data"), "text/csv")})
        assert res_no_ext.status_code == 400
        assert "Unsupported file format" in res_no_ext.json()["detail"]

    def test_upload_empty_csv_returns_400(self, client):
        """Empty 0-byte CSV file returns 400 Bad Request."""
        files = {"file": ("empty.csv", io.BytesIO(b""), "text/csv")}
        res = client.post("/api/upload", files=files)
        assert res.status_code == 400
        assert "File processing error" in res.json()["detail"]

    def test_upload_corrupt_csv_returns_400(self, client):
        """Corrupt non-CSV binary data returns 400 Bad Request."""
        files = {"file": ("corrupt.csv", io.BytesIO(b"\x00\x01\x02\x03\x04\xff"), "text/csv")}
        res = client.post("/api/upload", files=files)
        assert res.status_code == 400
        assert "File processing error" in res.json()["detail"]

    def test_upload_missing_required_columns_returns_400(self, client):
        """CSV missing canonical schema columns returns 400 Bad Request."""
        invalid_csv = b"colA,colB,colC\n1,2,3\n4,5,6"
        files = {"file": ("invalid_schema.csv", io.BytesIO(invalid_csv), "text/csv")}
        res = client.post("/api/upload", files=files)
        assert res.status_code == 400
        detail = res.json()["detail"]
        assert "No canonical columns could be mapped" in detail or "Schema validation failed" in detail

    def test_upload_missing_file_payload_returns_422(self, client):
        """POST /api/upload with no multipart payload returns 422 Unprocessable Entity."""
        res = client.post("/api/upload")
        assert res.status_code == 422


# ============================================================================
# 3. FUNCTION 28: GET UPLOAD STATUS (GET /api/status/{session_id})
# ============================================================================

class TestUploadStatusEndpoint:
    """Verifies Function 28: get_upload_status (GET /api/status/{session_id})."""

    def test_get_upload_status_ready(self, client, sample_csv_bytes):
        """Immediately after upload, status endpoint returns 200 with status='ready'."""
        files = {"file": ("test.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        sid = upload_res.json()["session_id"]

        status_res = client.get(f"/api/status/{sid}")
        assert status_res.status_code == 200
        data = status_res.json()
        assert data["session_id"] == sid
        assert data["status"] == "ready"

    def test_get_upload_status_whitespace_trimmed(self, client, sample_csv_bytes):
        """Endpoint trims leading/trailing whitespace around session_id."""
        files = {"file": ("test.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        sid = upload_res.json()["session_id"]

        status_res = client.get(f"/api/status/{sid}  ")
        assert status_res.status_code == 200
        assert status_res.json()["session_id"] == sid

    def test_get_upload_status_unknown_session_returns_404(self, client):
        """GET /api/status/{session_id} for unknown session returns 404 Not Found."""
        res = client.get("/api/status/non-existent-session-id-12345")
        assert res.status_code == 404
        assert "not found" in res.json()["detail"].lower()


# ============================================================================
# 4. FULL API LIFECYCLE & INTEGRATION FLOW
# ============================================================================

class TestFullApiLifecycle:
    """Verifies end-to-end multi-step workflow across all endpoints."""

    def test_complete_audit_lifecycle_e2e(self, client, sample_csv_bytes):
        """
        Executes complete audit lifecycle:
        Upload -> Check Status (ready) -> Run Analysis -> Check Status (completed)
        -> Query Results -> Get Summary -> Drill Down on Transaction.
        """
        # Step 1: Upload ledger
        files = {"file": ("lifecycle_ledger.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        assert upload_res.status_code == 201
        sid = upload_res.json()["session_id"]
        row_count = upload_res.json()["row_count"]

        # Step 2: Check status (ready)
        status_1 = client.get(f"/api/status/{sid}")
        assert status_1.status_code == 200
        assert status_1.json()["status"] == "ready"

        # Step 3: Trigger analysis
        analysis_res = client.post(f"/api/analysis/{sid}")
        assert analysis_res.status_code == 200
        analysis_data = analysis_res.json()
        assert analysis_data["session_id"] == sid
        assert analysis_data["total_transactions"] == row_count
        assert analysis_data["flagged_transactions"] >= 1

        # Step 4: Check status (completed)
        status_2 = client.get(f"/api/status/{sid}")
        assert status_2.status_code == 200
        assert status_2.json()["status"] == "completed"

        # Step 5: Query summary stats
        summary_res = client.get(f"/api/summary/{sid}")
        assert summary_res.status_code == 200
        summary = summary_res.json()
        assert summary["total_transactions"] == row_count
        assert (
            summary["high_risk_count"]
            + summary["medium_risk_count"]
            + summary["low_risk_count"]
            == row_count
        )

        # Step 6: Query results list
        results_res = client.get(f"/api/results/{sid}?limit=50")
        assert results_res.status_code == 200
        results_data = results_res.json()
        assert results_data["total_matching"] == row_count
        assert len(results_data["results"]) == row_count

        # Step 7: Drill down on specific transaction
        detail_res = client.get(f"/api/transactions/{sid}/TX_SPIKE")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["transaction"]["transaction_id"] == "TX_SPIKE"
        assert detail["transaction"]["amount"] == 75000.0
        assert len(detail["detections"]) == 3
        assert detail["risk"]["transaction_id"] == "TX_SPIKE"
        assert len(detail["ml_explanation"]) > 0

    def test_trigger_analysis_via_json_body(self, client, sample_csv_bytes):
        """Analysis can also be triggered via POST /api/analysis with JSON body."""
        files = {"file": ("body_test.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        sid = upload_res.json()["session_id"]

        res = client.post("/api/analysis", json={"session_id": sid})
        assert res.status_code == 200
        assert res.json()["session_id"] == sid

    def test_trigger_analysis_unknown_session_returns_404(self, client):
        """Triggering analysis on non-existent session returns 404 Not Found."""
        res = client.post("/api/analysis/unknown-session-abc-999")
        assert res.status_code == 404


# ============================================================================
# 5. FUNCTION 29: GET RESULTS (GET /api/results/{session_id})
# ============================================================================

class TestResultsEndpoint:
    """Verifies Function 29: get_results filtering, sorting, and pagination."""

    def test_results_unfiltered_defaults(self, client, analyzed_session_id):
        """Default query without filters returns all records up to default limit 100."""
        res = client.get(f"/api/results/{analyzed_session_id}")
        assert res.status_code == 200
        data = res.json()
        assert data["session_id"] == analyzed_session_id
        assert data["limit"] == 100
        assert data["offset"] == 0
        assert data["total_matching"] >= 27
        assert len(data["results"]) == data["total_matching"]

    def test_filter_by_risk_tier_high(self, client, analyzed_session_id):
        """Filtering by risk_tier=HIGH returns only HIGH risk transactions."""
        res = client.get(f"/api/results/{analyzed_session_id}?risk_tier=HIGH")
        assert res.status_code == 200
        data = res.json()
        assert data["total_matching"] >= 1
        for row in data["results"]:
            assert row["risk_tier"] == "HIGH"

    def test_filter_by_risk_tier_medium(self, client, analyzed_session_id):
        """Filtering by risk_tier=MEDIUM returns only MEDIUM risk transactions."""
        res = client.get(f"/api/results/{analyzed_session_id}?risk_tier=MEDIUM")
        assert res.status_code == 200
        data = res.json()
        for row in data["results"]:
            assert row["risk_tier"] == "MEDIUM"

    def test_filter_by_risk_tier_low(self, client, analyzed_session_id):
        """Filtering by risk_tier=LOW returns only LOW risk transactions."""
        res = client.get(f"/api/results/{analyzed_session_id}?risk_tier=LOW")
        assert res.status_code == 200
        data = res.json()
        assert data["total_matching"] >= 1
        for row in data["results"]:
            assert row["risk_tier"] == "LOW"

    def test_filter_by_risk_tier_case_insensitive(self, client, analyzed_session_id):
        """risk_tier query parameter is case-insensitive."""
        res_upper = client.get(f"/api/results/{analyzed_session_id}?risk_tier=HIGH")
        res_lower = client.get(f"/api/results/{analyzed_session_id}?risk_tier=high")
        assert res_upper.status_code == 200
        assert res_lower.status_code == 200
        assert res_upper.json()["total_matching"] == res_lower.json()["total_matching"]

    def test_filter_by_detector_isolation_forest(self, client, analyzed_session_id):
        """Filtering by detector=isolation_forest returns records flagged by IF."""
        res = client.get(f"/api/results/{analyzed_session_id}?detector=isolation_forest")
        assert res.status_code == 200
        data = res.json()
        for row in data["results"]:
            assert row.get("if_flagged") in (True, 1) or row.get("isolation_forest_flagged") in (True, 1)

    def test_filter_by_detector_duplicate(self, client, analyzed_session_id):
        """Filtering by detector=duplicate returns records flagged by duplicate detector."""
        res = client.get(f"/api/results/{analyzed_session_id}?detector=duplicate")
        assert res.status_code == 200
        data = res.json()
        for row in data["results"]:
            assert row.get("dup_flagged") in (True, 1) or row.get("duplicate_flagged") in (True, 1)

    def test_filter_by_detector_benford(self, client, analyzed_session_id):
        """Filtering by detector=benford returns records flagged by Benford detector."""
        res = client.get(f"/api/results/{analyzed_session_id}?detector=benford")
        assert res.status_code == 200
        data = res.json()
        for row in data["results"]:
            assert row.get("ben_flagged") in (True, 1) or row.get("benford_flagged") in (True, 1)

    def test_filter_by_account_head_exact(self, client, analyzed_session_id):
        """Filtering by account_head matches canonical ledger account."""
        res = client.get(f"/api/results/{analyzed_session_id}?account_head=Office Supplies")
        assert res.status_code == 200
        data = res.json()
        assert data["total_matching"] >= 26
        for row in data["results"]:
            assert row["account_head"].lower() == "office supplies"

    def test_filter_by_account_head_case_insensitive(self, client, analyzed_session_id):
        """account_head filter is case-insensitive."""
        res = client.get(f"/api/results/{analyzed_session_id}?account_head=consulting fees")
        assert res.status_code == 200
        data = res.json()
        assert data["total_matching"] == 2
        for row in data["results"]:
            assert "consulting fees" in row["account_head"].lower()

    def test_filter_by_account_head_no_matches(self, client, analyzed_session_id):
        """Filtering by non-existent account_head returns 0 matches."""
        res = client.get(f"/api/results/{analyzed_session_id}?account_head=NonExistentAccount")
        assert res.status_code == 200
        data = res.json()
        assert data["total_matching"] == 0
        assert data["results"] == []

    def test_pagination_limit_and_offset(self, client, analyzed_session_id):
        """Paging with limit and offset retrieves discrete non-overlapping segments."""
        page1 = client.get(f"/api/results/{analyzed_session_id}?limit=5&offset=0").json()
        page2 = client.get(f"/api/results/{analyzed_session_id}?limit=5&offset=5").json()

        assert len(page1["results"]) == 5
        assert len(page2["results"]) == 5

        ids_p1 = {r["transaction_id"] for r in page1["results"]}
        ids_p2 = {r["transaction_id"] for r in page2["results"]}
        assert ids_p1.isdisjoint(ids_p2), "Pages must not contain overlapping transactions"

    def test_pagination_offset_beyond_total(self, client, analyzed_session_id):
        """Offset beyond total matching records returns empty list with accurate total."""
        res = client.get(f"/api/results/{analyzed_session_id}?limit=10&offset=1000")
        assert res.status_code == 200
        data = res.json()
        assert data["total_matching"] >= 27
        assert data["results"] == []

    @pytest.mark.parametrize("invalid_param,status_code", [
        ("limit=0", 422),
        ("limit=-1", 422),
        ("limit=1001", 422),
        ("offset=-1", 422),
    ])
    def test_pagination_validation_errors(self, client, analyzed_session_id, invalid_param, status_code):
        """Invalid pagination parameters trigger 422 validation errors."""
        res = client.get(f"/api/results/{analyzed_session_id}?{invalid_param}")
        assert res.status_code == status_code

    def test_combined_filters(self, client, analyzed_session_id):
        """Multiple query parameters (risk_tier, account_head, limit) combine conjunctively."""
        res = client.get(
            f"/api/results/{analyzed_session_id}?risk_tier=HIGH&account_head=Office Supplies&limit=10"
        )
        assert res.status_code == 200
        data = res.json()
        for row in data["results"]:
            assert row["risk_tier"] == "HIGH"
            assert row["account_head"].lower() == "office supplies"

    def test_results_unknown_session_returns_404(self, client):
        """GET /api/results/{session_id} for unknown session returns 404 Not Found."""
        res = client.get("/api/results/unknown-session-results-123")
        assert res.status_code == 404
        assert "not found" in res.json()["detail"].lower()

    def test_results_before_analysis_returns_404(self, client, sample_csv_bytes):
        """GET /api/results/{session_id} on uploaded session before analysis returns 404."""
        files = {"file": ("unprocessed.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        sid = upload_res.json()["session_id"]

        res = client.get(f"/api/results/{sid}")
        assert res.status_code == 404
        assert "Please trigger analysis first" in res.json()["detail"]


# ============================================================================
# 6. FUNCTION 30: GET SUMMARY STATS (GET /api/summary/{session_id})
# ============================================================================

class TestSummaryStatsEndpoint:
    """Verifies Function 30: get_summary_stats (GET /api/summary/{session_id})."""

    def test_summary_stats_structure_and_types(self, client, analyzed_session_id):
        """Summary stats returns expected fields with correct primitive types."""
        res = client.get(f"/api/summary/{analyzed_session_id}")
        assert res.status_code == 200
        data = res.json()

        assert data["session_id"] == analyzed_session_id
        assert isinstance(data["total_transactions"], int)
        assert isinstance(data["flagged_transactions"], int)
        assert isinstance(data["high_risk_count"], int)
        assert isinstance(data["medium_risk_count"], int)
        assert isinstance(data["low_risk_count"], int)
        assert isinstance(data["total_amount_flagged"], (int, float))
        assert isinstance(data["detector_counts"], dict)

        det_counts = data["detector_counts"]
        for key in ["isolation_forest", "duplicate", "benford"]:
            assert key in det_counts
            assert isinstance(det_counts[key], int)
            assert det_counts[key] >= 0

    def test_summary_stats_mathematical_consistency(self, client, analyzed_session_id):
        """Summary metrics adhere to audit accounting identities."""
        data = client.get(f"/api/summary/{analyzed_session_id}").json()

        total = data["total_transactions"]
        high = data["high_risk_count"]
        med = data["medium_risk_count"]
        low = data["low_risk_count"]

        # Risk tier accounting identity
        assert high + med + low == total, "Risk tier sums must strictly equal total transactions"
        assert data["flagged_transactions"] <= total
        assert data["total_amount_flagged"] >= 0.0

    def test_summary_stats_unknown_session_returns_404(self, client):
        """Summary request for non-existent session returns 404 Not Found."""
        res = client.get("/api/summary/non-existent-session-summary")
        assert res.status_code == 404

    def test_summary_stats_before_analysis_returns_404(self, client, sample_csv_bytes):
        """Summary request before running analysis returns 404 Not Found."""
        files = {"file": ("unprocessed.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        sid = upload_res.json()["session_id"]

        res = client.get(f"/api/summary/{sid}")
        assert res.status_code == 404


# ============================================================================
# 7. FUNCTION 31: GET TRANSACTION DETAIL (GET /api/transactions/{session_id}/{transaction_id})
# ============================================================================

class TestTransactionDetailEndpoint:
    """Verifies Function 31: get_transaction_detail drill-down audit evidence."""

    def test_transaction_detail_spike_anomaly(self, client, analyzed_session_id):
        """Drill-down for high amount spike anomaly contains evidence from all detectors."""
        res = client.get(f"/api/transactions/{analyzed_session_id}/TX_SPIKE")
        assert res.status_code == 200
        data = res.json()

        # 1. Canonical transaction attributes
        tx = data["transaction"]
        assert tx["transaction_id"] == "TX_SPIKE"
        assert tx["amount"] == 75000.0
        assert tx["account_head"].lower() == "office supplies"
        assert tx["counterparty_name"].upper() == "STATIONERY DEPOT"
        assert tx["debit_credit"] == "Dr"

        # 2. Detector outputs
        detections = data["detections"]
        assert len(detections) == 3
        detector_names = {d["detector_name"] for d in detections}
        assert detector_names == {"isolation_forest", "duplicate", "benford"}

        for d in detections:
            assert isinstance(d["is_flagged"], bool)
            assert 0.0 <= d["score"] <= 1.0
            assert isinstance(d["reason"], str) and len(d["reason"]) > 0

        # 3. Aggregated risk score
        risk = data["risk"]
        assert risk["transaction_id"] == "TX_SPIKE"
        assert 0.0 <= risk["composite_score"] <= 1.0
        assert risk["risk_tier"] == "HIGH"
        assert isinstance(risk["contributing_detectors"], list)
        assert len(risk["top_reason"]) > 0

        # 4. ML / SHAP explanation narrative
        assert isinstance(data["ml_explanation"], str)
        assert len(data["ml_explanation"]) > 0

    def test_transaction_detail_normal_transaction(self, client, analyzed_session_id):
        """Drill-down for normal transaction verifies low/medium risk evaluation."""
        res = client.get(f"/api/transactions/{analyzed_session_id}/TX_000")
        assert res.status_code == 200
        data = res.json()

        tx = data["transaction"]
        assert tx["transaction_id"] == "TX_000"
        assert tx["amount"] == 100.0
        assert data["risk"]["risk_tier"] in ["LOW", "MEDIUM"]

    def test_transaction_detail_unknown_transaction_returns_404(self, client, analyzed_session_id):
        """Drill-down for unknown transaction ID in valid session returns 404 Not Found."""
        res = client.get(f"/api/transactions/{analyzed_session_id}/TX_NON_EXISTENT")
        assert res.status_code == 404
        assert "not found" in res.json()["detail"].lower()

    def test_transaction_detail_unknown_session_returns_404(self, client):
        """Drill-down for unknown session returns 404 Not Found."""
        res = client.get("/api/transactions/unknown-session-detail/TX_001")
        assert res.status_code == 404

    def test_transaction_detail_before_analysis_returns_404(self, client, sample_csv_bytes):
        """Drill-down on uploaded session before analysis returns 404 Not Found."""
        files = {"file": ("unprocessed.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        upload_res = client.post("/api/upload", files=files)
        sid = upload_res.json()["session_id"]

        res = client.get(f"/api/transactions/{sid}/TX_000")
        assert res.status_code == 404


# ============================================================================
# 8. JSON SERIALIZATION SAFETY & DATA TYPES
# ============================================================================

class TestJsonSerializationSafety:
    """Verifies that all endpoint outputs are pure JSON-serializable without numpy leaks."""

    def test_json_dumps_all_api_responses(self, client, analyzed_session_id):
        """Standard json.dumps succeeds on all endpoint payloads without TypeError."""
        # 1. Health
        health_res = client.get("/health")
        json.dumps(health_res.json())

        # 2. Status
        status_res = client.get(f"/api/status/{analyzed_session_id}")
        json.dumps(status_res.json())

        # 3. Summary
        summary_res = client.get(f"/api/summary/{analyzed_session_id}")
        json.dumps(summary_res.json())

        # 4. Results
        results_res = client.get(f"/api/results/{analyzed_session_id}")
        json.dumps(results_res.json())

        # 5. Detail
        detail_res = client.get(f"/api/transactions/{analyzed_session_id}/TX_SPIKE")
        json.dumps(detail_res.json())

    def test_no_numpy_types_in_results_payload(self, client, analyzed_session_id):
        """Every field in results list consists solely of native Python types."""
        results = client.get(f"/api/results/{analyzed_session_id}").json()["results"]
        assert len(results) > 0

        for row in results:
            for k, v in row.items():
                # Value must NOT be a numpy scalar or array
                assert not isinstance(v, (np.generic, np.ndarray)), (
                    f"Numpy type leaked in key '{k}': {type(v)}"
                )
                # Value must be valid native Python type
                assert isinstance(v, (str, int, float, bool, list, dict, type(None))), (
                    f"Unexpected non-native type in key '{k}': {type(v)}"
                )
                # Floats must not be NaN or Inf
                if isinstance(v, float):
                    assert not math.isnan(v), f"NaN float found in key '{k}'"
                    assert not math.isinf(v), f"Inf float found in key '{k}'"

    def test_no_numpy_types_in_summary_payload(self, client, analyzed_session_id):
        """Summary stats payload contains solely native Python types."""
        summary = client.get(f"/api/summary/{analyzed_session_id}").json()

        for k, v in summary.items():
            if isinstance(v, dict):
                for dk, dv in v.items():
                    assert not isinstance(dv, (np.generic, np.ndarray))
                    assert isinstance(dv, (str, int, float, bool, type(None)))
            else:
                assert not isinstance(v, (np.generic, np.ndarray))
                assert isinstance(v, (str, int, float, bool, type(None)))

    def test_no_numpy_types_in_transaction_detail_payload(self, client, analyzed_session_id):
        """Transaction detail payload contains solely native Python types."""
        detail = client.get(f"/api/transactions/{analyzed_session_id}/TX_SPIKE").json()

        # Check transaction attributes
        for k, v in detail["transaction"].items():
            assert not isinstance(v, (np.generic, np.ndarray)), f"Numpy type leaked in transaction.{k}"
            assert isinstance(v, (str, int, float, bool, type(None)))

        # Check detections
        for det in detail["detections"]:
            for k, v in det.items():
                assert not isinstance(v, (np.generic, np.ndarray)), f"Numpy type leaked in detection.{k}"

        # Check risk
        for k, v in detail["risk"].items():
            assert not isinstance(v, (np.generic, np.ndarray)), f"Numpy type leaked in risk.{k}"

    def test_detector_flags_type_consistency(self, client, analyzed_session_id):
        """
        Verifies that detector boolean flags in GET /api/results are serializable
        and truthy-evaluable as valid Python types (int/bool).
        """
        results = client.get(f"/api/results/{analyzed_session_id}").json()["results"]
        first_row = results[0]
        # In backend/app/routers/analysis.py, flags are serialized as 1 or 0 (int) or bool
        assert type(first_row.get("is_flagged")) in (int, bool)
        assert type(first_row.get("if_flagged")) in (int, bool)
        assert type(first_row.get("dup_flagged")) in (int, bool)
        assert type(first_row.get("ben_flagged")) in (int, bool)


# ============================================================================
# 9. MULTI-SESSION ISOLATION & STATUS CODE MATRIX
# ============================================================================

class TestSessionIsolationAndStatusCodeMatrix:
    """Verifies isolation between multiple sessions and standard HTTP status codes."""

    def test_multi_session_isolation(self, client, sample_csv_bytes):
        """Concurrent or multiple sessions remain completely isolated in storage."""
        # Session A
        files_a = {"file": ("ledger_a.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        res_a = client.post("/api/upload", files=files_a)
        sid_a = res_a.json()["session_id"]

        # Session B
        files_b = {"file": ("ledger_b.csv", io.BytesIO(sample_csv_bytes), "text/csv")}
        res_b = client.post("/api/upload", files=files_b)
        sid_b = res_b.json()["session_id"]

        assert sid_a != sid_b

        # Run analysis ONLY on Session A
        client.post(f"/api/analysis/{sid_a}")

        # Status A is completed, Status B is ready
        assert client.get(f"/api/status/{sid_a}").json()["status"] == "completed"
        assert client.get(f"/api/status/{sid_b}").json()["status"] == "ready"

        # Session A has results, Session B does not
        assert client.get(f"/api/results/{sid_a}").status_code == 200
        assert client.get(f"/api/results/{sid_b}").status_code == 404

        # Session A has summary, Session B does not
        assert client.get(f"/api/summary/{sid_a}").status_code == 200
        assert client.get(f"/api/summary/{sid_b}").status_code == 404

    def test_http_status_code_matrix(self, client, analyzed_session_id):
        """Comprehensive verification of standard REST HTTP status code adherence."""
        # 201 Created: Upload
        dummy_csv = b"transaction_id,Date,account,counterparty,Amount,Dr/Cr\nTX1,2025-01-01,Cash,Bank,100,Dr"
        res_upload = client.post("/api/upload", files={"file": ("mini.csv", io.BytesIO(dummy_csv), "text/csv")})
        assert res_upload.status_code == 201

        # 200 OK: Queries
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get(f"/api/status/{analyzed_session_id}").status_code == 200
        assert client.get(f"/api/results/{analyzed_session_id}").status_code == 200
        assert client.get(f"/api/summary/{analyzed_session_id}").status_code == 200
        assert client.get(f"/api/transactions/{analyzed_session_id}/TX_SPIKE").status_code == 200

        # 400 Bad Request: Malformed input / invalid format
        assert client.post("/api/upload", files={"file": ("bad.pdf", io.BytesIO(b"abc"), "application/pdf")}).status_code == 400

        # 404 Not Found: Unknown session or unknown transaction
        assert client.get("/api/status/missing-session").status_code == 404
        assert client.get("/api/results/missing-session").status_code == 404
        assert client.get("/api/summary/missing-session").status_code == 404
        assert client.get(f"/api/transactions/{analyzed_session_id}/UNKNOWN_TX").status_code == 404

        # 422 Unprocessable Entity: Validation error on input types or query bounds
        assert client.post("/api/upload").status_code == 422
        assert client.get(f"/api/results/{analyzed_session_id}?limit=-1").status_code == 422

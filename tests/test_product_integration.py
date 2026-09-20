"""Tests for the browser-facing audit workflow and its stable API contract."""
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import app


DEMO_FILE = Path(__file__).parents[1] / "samples" / "demo_transactions.csv"


def test_demo_upload_to_ranked_drilldown_workflow():
    """The bundled demo must exercise the same endpoints used by Streamlit."""
    client = TestClient(app)
    upload = client.post(
        "/api/upload",
        files={"file": (DEMO_FILE.name, DEMO_FILE.read_bytes(), "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    session_id = upload.json()["session_id"]

    # The public product path is an alias of the established analysis route.
    analyzed = client.post(f"/api/analyze/{session_id}")
    assert analyzed.status_code == 200, analyzed.text
    assert analyzed.json()["total_transactions"] == 14

    summary = client.get(f"/api/results/{session_id}/summary")
    assert summary.status_code == 200, summary.text
    assert summary.json()["total_transactions"] == 14

    worklist = client.get(f"/api/results/{session_id}", params={"limit": 100, "ranked": True})
    assert worklist.status_code == 200, worklist.text
    rows = worklist.json()["results"]
    assert [row["rank"] for row in rows] == list(range(1, len(rows) + 1))
    assert [row["composite_score"] for row in rows] == sorted(
        (row["composite_score"] for row in rows), reverse=True
    )

    detail = client.get(f"/api/transactions/{session_id}/{rows[0]['transaction_id']}")
    assert detail.status_code == 200, detail.text
    detail_payload = detail.json()
    detectors = detail_payload["detections"] + detail_payload["supplemental_detections"]
    assert {detector["detector_name"] for detector in detectors} >= {
        "isolation_forest", "duplicate", "benford"
    }
    assert all(0.0 <= detector["score"] <= 1.0 for detector in detectors)
    assert all("metadata" in detector for detector in detectors)


def test_compatible_upload_status_alias():
    client = TestClient(app)
    upload = client.post(
        "/api/upload",
        files={"file": (DEMO_FILE.name, DEMO_FILE.read_bytes(), "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    session_id = upload.json()["session_id"]

    response = client.get(f"/api/upload/status/{session_id}")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"

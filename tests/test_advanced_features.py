"""Regression coverage for advanced audit expansion endpoints and safe helpers."""

import io

from fastapi.testclient import TestClient

from backend.app.integration.erp_bridge import (
    generate_query_template,
    prepare_export_query,
    suggest_column_mappings,
    validate_read_only_sql,
)
from backend.app.main import create_app
from backend.app.storage.session_store import clear_store


def _client_with_analysis() -> tuple[TestClient, str]:
    clear_store()
    client = TestClient(create_app())
    rows = ["Voucher No,Date,Ledger,Party,Amount,Dr/Cr,Created At"]
    rows.extend(
        f"V{i},2025-03-{(i % 20) + 1:02d},Travel Expense,Vendor {i % 2},1000,Dr,2025-03-{(i % 20) + 1:02d} 12:00"
        for i in range(30)
    )
    upload = client.post("/api/upload", files={"file": ("ledger.csv", io.BytesIO("\n".join(rows).encode()), "text/csv")})
    assert upload.status_code == 201
    session_id = upload.json()["session_id"]
    assert client.post(f"/api/analysis/{session_id}").status_code == 200
    return client, session_id


def test_read_only_sql_validation_rejects_mutations_and_multi_statement():
    assert validate_read_only_sql("SELECT * FROM vouchers")["read_only"] is True
    blocked = validate_read_only_sql("SELECT * FROM vouchers; DELETE FROM vouchers")
    assert blocked["read_only"] is False
    assert blocked["violations"]


def test_mapping_suggestions_and_template_require_reviewable_identifiers():
    suggestions = suggest_column_mappings(["Voucher No", "Date", "Ledger", "Amount", "Dr/Cr"])
    tx = next(item for item in suggestions if item["canonical_field"] == "transaction_id")
    assert tx["suggested_source_column"] == "Voucher No"
    template = generate_query_template("dbo.vouchers", {
        "transaction_id": "voucher_no",
        "entry_date": "entry_date",
        "account_head": "ledger",
        "amount": "amount",
        "debit_credit": "dr_cr",
    })
    assert "FROM dbo.vouchers" in template["query_template"]


def test_prepare_export_query_builds_a_canonical_export_without_execution():
    prepared = prepare_export_query(
        "SELECT voucher_no, entry_date, ledger, party, amount, dr_cr FROM dbo.vouchers"
    )
    assert prepared["read_only"] is True
    assert "WITH audit_source AS" in prepared["export_query"]
    assert "audit_source.voucher_no AS transaction_id" in prepared["export_query"]
    assert prepare_export_query("SELECT * FROM dbo.vouchers")["read_only"] is False


def test_advanced_analytics_and_investigation_endpoints():
    client, session_id = _client_with_analysis()
    try:
        accounts = client.get(f"/api/analytics/{session_id}/accounts")
        counterparties = client.get(f"/api/analytics/{session_id}/counterparties")
        quality = client.get(f"/api/analytics/{session_id}/data-quality")
        assert accounts.status_code == counterparties.status_code == quality.status_code == 200
        assert accounts.json()["accounts"][0]["account_head"] == "TRAVEL EXPENSE"
        assert quality.json()["rows_analyzed"] == 30

        update = client.put(
            f"/api/investigations/{session_id}/V0",
            json={"review_status": "UNDER_REVIEW", "reviewer": "CA Reviewer"},
        )
        assert update.status_code == 200
        note = client.post(
            f"/api/investigations/{session_id}/V0/notes",
            json={"text": "Obtain supporting invoice before closure.", "author": "CA Reviewer"},
        )
        assert note.status_code == 201
        listing = client.get(f"/api/investigations/{session_id}")
        assert listing.status_code == 200
        record = listing.json()["investigations"][0]
        assert record["review_status"] == "UNDER_REVIEW"
        assert len(record["notes"]) == 1

        query_check = client.post("/api/data-sources/query/validate", json={"query": "SELECT * FROM vouchers"})
        prepare_check = client.post("/api/data-sources/query/prepare", json={"query": "SELECT voucher_no, entry_date, ledger, amount, dr_cr FROM vouchers"})
        mapping_check = client.post("/api/data-sources/mapping/suggest", json={"columns": ["Voucher No", "Date", "Ledger", "Amount", "Dr/Cr"]})
        assert query_check.status_code == prepare_check.status_code == mapping_check.status_code == 200
        assert query_check.json()["read_only"] is True
        assert prepare_check.json()["export_query"]
        assert mapping_check.json()["suggestions"]
    finally:
        client.close()
        clear_store()

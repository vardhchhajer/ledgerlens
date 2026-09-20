import json

import pandas as pd

from backend.app.ingestion.loaders import apply_reviewed_column_mapping, load_json_records
from backend.app.services import gemini_audit


class _FakeResponse:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "mappings": [
                    {"canonical_field": "transaction_id", "source_column": "Voucher Ref", "confidence": "high", "reason": "Voucher reference is unique."},
                    {"canonical_field": "entry_date", "source_column": "Posting Dt", "confidence": "high", "reason": "Date field."},
                    {"canonical_field": "account_head", "source_column": "Ledger Name", "confidence": "high", "reason": "Ledger field."},
                    {"canonical_field": "amount", "source_column": "Net Value", "confidence": "high", "reason": "Numeric monetary field."},
                    {"canonical_field": "debit_credit", "source_column": "Dr Cr", "confidence": "high", "reason": "Direction field."},
                ],
                "unmapped_columns": [], "review_notes": ["Confirm sample mapping."], "ready_for_review": True,
            })}]}}]
        }


def test_reviewed_mapping_renames_only_approved_columns():
    frame = pd.DataFrame({"Voucher Ref": ["A1"], "Posting Dt": ["2026-01-01"], "Other": [1]})
    mapped = apply_reviewed_column_mapping(frame, {"transaction_id": "Voucher Ref", "entry_date": "Posting Dt"})
    assert list(mapped.columns) == ["transaction_id", "entry_date", "Other"]
    assert mapped.iloc[0]["transaction_id"] == "A1"


def test_json_rows_loader_accepts_common_wrapper(tmp_path):
    source = tmp_path / "export.json"
    source.write_text(json.dumps({"rows": [{"Voucher": "A1", "Amount": 1000}]}), encoding="utf-8")
    loaded = load_json_records(source)
    assert loaded.to_dict(orient="records") == [{"Voucher": "A1", "Amount": 1000}]


def test_import_assistant_uses_redacted_preview_and_validates_mapping(monkeypatch):
    sent_payload = {}

    def fake_post(*args, **kwargs):
        sent_payload.update(kwargs["json"])
        return _FakeResponse()

    monkeypatch.setenv("LEDGERLENS_GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_audit.requests, "post", fake_post)
    result = gemini_audit.suggest_import_mapping(
        ["Voucher Ref", "Posting Dt", "Ledger Name", "Net Value", "Dr Cr", "GSTIN"],
        [{"Voucher Ref": "V-1", "Posting Dt": "2026-01-01", "Ledger Name": "Travel", "Net Value": 1000, "Dr Cr": "Dr", "GSTIN": "27ABCDE1234F1Z5"}],
    )
    assert result["ready_for_review"] is True
    assert result["mapping"]["amount"] == "Net Value"
    prompt = sent_payload["contents"][0]["parts"][0]["text"]
    assert "27ABCDE1234F1Z5" not in prompt
    assert "[REDACTED]" in prompt


def test_transaction_explanation_strips_unexpected_response_shapes(monkeypatch):
    monkeypatch.setenv("LEDGERLENS_GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_audit.requests, "post", lambda *args, **kwargs: _FakeResponse())
    response = gemini_audit.explain_transaction({"transaction": {"transaction_id": "A1"}})
    assert response["provider"] == "Gemini"
    assert isinstance(response["guidance"]["suggested_audit_procedures"], list)

"""Optional grounded Gemini assistance endpoints."""

from __future__ import annotations

import os
import tempfile

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.app.ingestion.loaders import detect_source_format, load_csv, load_delimited, load_excel, load_json_records, parse_tally_xml
from backend.app.services.gemini_audit import GeminiAuditError, explain_transaction, suggest_import_mapping
from backend.app.storage.session_store import load_results


router = APIRouter()
ALLOWED_IMPORT_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".xlsx", ".xls", ".xml"}


def _read_preview(path: str, source_format: str) -> pd.DataFrame:
    if source_format == "csv":
        return load_csv(path)
    if source_format == "delimited":
        return load_delimited(path)
    if source_format == "json":
        return load_json_records(path)
    if source_format == "excel":
        return load_excel(path)
    if source_format == "tally_xml":
        return parse_tally_xml(path)
    raise ValueError("This export cannot be previewed locally. Export it as CSV, Excel, TSV, JSON rows, or Tally XML.")


@router.post("/ai/import-assist")
async def import_assist(file: UploadFile = File(...)):
    """Read a supported tabular export locally and request a redacted mapping proposal."""
    filename = file.filename or ""
    suffix = os.path.splitext(filename)[1].lower()
    if suffix not in ALLOWED_IMPORT_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The AI import assistant supports CSV, TSV/TXT, JSON rows, Excel, and Tally XML. Export proprietary backups to one of these formats first.",
        )
    content = await file.read(5_000_001)
    if len(content) > 5_000_000:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Use a file below 5 MB for AI mapping preview.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
        temporary.write(content)
        temporary_path = temporary.name
    try:
        source_format = detect_source_format(temporary_path)
        raw = _read_preview(temporary_path, source_format)
        if raw.empty:
            raise ValueError("The export contains no rows to preview.")
        columns = [str(column) for column in raw.columns]
        rows = raw.head(12).where(pd.notna(raw.head(12)), None).to_dict(orient="records")
        return {"source_format": source_format, **suggest_import_mapping(columns, rows)}
    except GeminiAuditError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


@router.post("/ai/transactions/{session_id}/{transaction_id}/explanation")
async def transaction_explanation(session_id: str, transaction_id: str):
    """Generate optional audit guidance from one analyzed transaction's stored evidence."""
    try:
        results = load_results(session_id.strip())
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analyze this audit environment before requesting AI guidance.")
    matched = results[results["transaction_id"].astype(str).str.strip() == transaction_id.strip()]
    if matched.empty:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found in this audit environment.")
    row = matched.iloc[0]
    context = {
        "transaction": {
            key: row.get(key) for key in (
                "transaction_id", "entry_date", "account_head", "counterparty_name", "amount", "debit_credit",
                "reference_no", "description", "posting_timestamp", "taxable_amount", "gst_amount", "gst_rate", "currency",
            )
        },
        "risk": {
            "risk_tier": row.get("risk_tier"),
            "composite_score": row.get("composite_score"),
            "top_reason": row.get("top_reason"),
            "contributing_detectors": row.get("contributing_detectors"),
        },
        "detector_evidence": row.get("detector_evidence", {}),
        "existing_ml_explanation": row.get("ml_explanation", ""),
        "top_ml_features": row.get("shap_top_features", []),
    }
    try:
        return explain_transaction(context)
    except GeminiAuditError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

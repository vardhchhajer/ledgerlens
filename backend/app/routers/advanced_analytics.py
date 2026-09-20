"""Audit-centric roll-ups and data coverage endpoints."""

from fastapi import APIRouter, HTTPException, status

from backend.app.processing.entity_analytics import (
    build_account_risk,
    build_counterparty_risk,
    build_data_quality_coverage,
)
from backend.app.storage.session_store import get_session_metadata, load_dataframe, load_results


router = APIRouter()


def _load_analyzed(session_id: str):
    sid = session_id.strip()
    try:
        return sid, load_results(sid)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis results for session '{sid}' not found. Please run analysis first.",
        )


@router.get("/analytics/{session_id}/accounts")
async def account_risk(session_id: str):
    sid, results = _load_analyzed(session_id)
    return {
        "session_id": sid,
        "basis": "Prioritisation is based on recorded anomaly signals and risk scores, not a fraud conclusion.",
        "accounts": build_account_risk(results),
    }


@router.get("/analytics/{session_id}/counterparties")
async def counterparty_risk(session_id: str):
    sid, results = _load_analyzed(session_id)
    return {
        "session_id": sid,
        "basis": "Prioritisation is based on recorded anomaly signals and risk scores, not a fraud conclusion.",
        "counterparties": build_counterparty_risk(results),
    }


@router.get("/analytics/{session_id}/data-quality")
async def data_quality(session_id: str):
    sid = session_id.strip()
    try:
        return {
            "session_id": sid,
            **build_data_quality_coverage(load_dataframe(sid), get_session_metadata(sid)),
        }
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{sid}' not found.")

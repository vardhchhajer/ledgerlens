"""Reviewer investigation records with in-memory, session-scoped audit trails."""

from fastapi import APIRouter, HTTPException, status

from backend.app.models.schemas import InvestigationNoteCreate, InvestigationStatusUpdate
from backend.app.storage.session_store import (
    add_investigation_note,
    get_investigation,
    list_investigations,
    load_results,
    update_investigation,
)


router = APIRouter()


def _ensure_transaction(session_id: str, transaction_id: str) -> tuple[str, str]:
    sid, tid = session_id.strip(), transaction_id.strip()
    try:
        results = load_results(sid)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Analysis results for session '{sid}' not found.")
    if not tid or not results["transaction_id"].astype(str).eq(tid).any():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Transaction '{tid}' not found in session '{sid}'.")
    return sid, tid


@router.get("/investigations/{session_id}")
async def investigations(session_id: str):
    sid = session_id.strip()
    try:
        return {"session_id": sid, "storage": "sqlite_persisted_session", "investigations": list_investigations(sid)}
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{sid}' not found.")


@router.get("/investigations/{session_id}/{transaction_id}")
async def investigation_detail(session_id: str, transaction_id: str):
    sid, tid = _ensure_transaction(session_id, transaction_id)
    record = get_investigation(sid, tid)
    return {"session_id": sid, "investigation": record}


@router.put("/investigations/{session_id}/{transaction_id}")
async def set_investigation_status(session_id: str, transaction_id: str, payload: InvestigationStatusUpdate):
    sid, tid = _ensure_transaction(session_id, transaction_id)
    return {"session_id": sid, "investigation": update_investigation(sid, tid, payload.review_status, payload.reviewer)}


@router.post("/investigations/{session_id}/{transaction_id}/notes", status_code=status.HTTP_201_CREATED)
async def create_investigation_note(session_id: str, transaction_id: str, payload: InvestigationNoteCreate):
    sid, tid = _ensure_transaction(session_id, transaction_id)
    return {"session_id": sid, "investigation": add_investigation_note(sid, tid, payload.text.strip(), payload.author)}

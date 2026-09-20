"""Transaction Drill-Down Router.

Implements Function 31: get_transaction_detail
Provides granular audit evidence, detector scores, and natural language explanations.
"""

from typing import Any, Dict, List
import math
import pandas as pd
from fastapi import APIRouter, HTTPException, status

from backend.app.models.schemas import DetectionResult, RiskScore, TransactionDetailResponse
from backend.app.storage.session_store import load_results

router = APIRouter()


@router.get("/transactions/{session_id}/{transaction_id}", response_model=TransactionDetailResponse)
async def get_transaction_detail(session_id: str, transaction_id: str):
    """Retrieve in-depth audit drill-down for a single transaction."""
    sid = session_id.strip()
    tid = transaction_id.strip()

    try:
        results_df = load_results(sid)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session or analysis results for '{sid}' not found.",
        )

    # Locate transaction
    match = results_df[results_df["transaction_id"].astype(str).str.strip() == tid]
    if match.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction '{tid}' not found in session '{sid}'.",
        )

    row = match.iloc[0]

    # Transaction canonical attributes
    def optional_text(value: Any) -> Any:
        if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
            return None
        text = str(value).strip()
        return text or None

    def numeric(value: Any, default: float = 0.0) -> float:
        try:
            result = float(value)
            return result if math.isfinite(result) else default
        except (TypeError, ValueError):
            return default

    tx_data: Dict[str, Any] = {
        "transaction_id": tid,
        "entry_date": str(row.get("entry_date")),
        "account_head": str(row.get("account_head")),
        "counterparty_name": str(row.get("counterparty_name")),
        "amount": numeric(row.get("amount", 0.0)),
        "debit_credit": optional_text(row.get("debit_credit")),
        "reference_no": optional_text(row.get("reference_no")),
        "description": optional_text(row.get("description")),
    }
    for field in (
        "source_transaction_id", "currency", "counterparty_gstin",
        "posting_timestamp", "taxable_amount", "gst_amount", "gst_rate",
    ):
        if field in row.index:
            value = row.get(field)
            tx_data[field] = numeric(value) if field in {"taxable_amount", "gst_amount", "gst_rate"} else optional_text(value)

    evidence = row.get("detector_evidence", {})
    if not isinstance(evidence, dict):
        evidence = {}

    core_detector_specs = (
        ("isolation_forest", "if_flagged", "if_score", "Isolation Forest anomaly score"),
        ("duplicate", "dup_flagged", "dup_score", "Potential duplicate pattern detected"),
        ("benford", "ben_flagged", "ben_score", "Leading-digit distribution review signal"),
        ("round_trip", "round_trip_flagged", "round_trip_score", "Same-party debit/credit reversal review signal"),
        ("backdated_entry", "backdated_entry_flagged", "backdated_entry_score", "Posting-delay review signal"),
        ("gst_mismatch", "gst_mismatch_flagged", "gst_mismatch_score", "GST consistency review signal"),
        ("month_end_spike", "month_end_spike_flagged", "month_end_spike_score", "Month-end amount review signal"),
    )
    detections: List[DetectionResult] = []
    for detector_name, flag_column, score_column, label in core_detector_specs:
        score = numeric(row.get(score_column, 0.0))
        flagged = bool(row.get(flag_column, False))
        detections.append(DetectionResult(
            transaction_id=tid,
            detector_name=detector_name,
            is_flagged=flagged,
            score=max(0.0, min(1.0, score)),
            reason=(label if flagged else f"No {detector_name.replace('_', ' ')} review signal recorded"),
            metadata=evidence.get(detector_name, {}),
        ))

    # The original public response contains the three AIM 2 core detectors.
    # Preserve that contract while making additional accounting-context rules
    # available to the dashboard as explicitly supplemental evidence.
    supplemental_detections = detections[3:]
    detections = detections[:3]

    # Reconstruct composite risk score
    contributing = row.get("contributing_detectors", [])
    if isinstance(contributing, str):
        contributing = [c.strip() for c in contributing.split(",") if c.strip()]
    elif not isinstance(contributing, list):
        contributing = []

    risk = RiskScore(
        transaction_id=tid,
        composite_score=float(row.get("composite_score", 0.0)),
        risk_tier=str(row.get("risk_tier", "LOW")),
        contributing_detectors=contributing,
        top_reason=str(row.get("top_reason", "Normal transaction")),
    )

    ml_explanation = str(row.get("ml_explanation", ""))

    return TransactionDetailResponse(
        transaction=tx_data,
        detections=detections,
        supplemental_detections=supplemental_detections,
        risk=risk,
        ml_explanation=ml_explanation,
    )

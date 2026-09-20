"""Analysis and Reporting Router.

Implements:
- Function 26 route: run_analysis
- Function 29: get_results
- Function 30: get_summary_stats
"""

import asyncio
import logging
import math
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from backend.app.models.schemas import AnalysisRequest, AnalysisResult
from backend.app.processing.analysis_orchestrator import run_analysis
from backend.app.storage.session_store import load_results

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/analysis/{session_id}", response_model=AnalysisResult)
@router.post("/analyze/{session_id}", response_model=AnalysisResult, include_in_schema=False)
async def trigger_analysis_by_path(session_id: str):
    """Trigger full audit anomaly detection analysis for session_id."""
    sid = session_id.strip()
    try:
        logger.info("analysis_started session=%s", sid)
        result = await asyncio.to_thread(run_analysis, sid)
        logger.info("analysis_completed session=%s transactions=%s", sid, result.total_transactions)
        return result
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@router.post("/analysis", response_model=AnalysisResult)
async def trigger_analysis_by_body(payload: AnalysisRequest):
    """Trigger full audit analysis via request payload."""
    return await trigger_analysis_by_path(payload.session_id)


@router.get("/results/{session_id}")
async def get_results(
    session_id: str,
    risk_tier: Optional[str] = Query(None, description="Filter by risk tier (LOW, MEDIUM, HIGH)"),
    detector: Optional[str] = Query(None, description="Filter by contributing detector"),
    account_head: Optional[str] = Query(None, description="Filter by account head"),
    ranked: bool = Query(False, description="Order the response as a risk-prioritized review worklist"),
    limit: int = Query(100, ge=1, le=1000, description="Max records to return"),
    offset: int = Query(0, ge=0, description="Record offset for pagination"),
):
    """Retrieve filtered audit analysis results for a completed session."""
    sid = session_id.strip()
    try:
        results_df = load_results(sid)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis results for session '{sid}' not found. Please trigger analysis first.",
        )

    filtered = results_df.copy()

    # 1. Filter by risk tier
    if risk_tier:
        tier_upper = risk_tier.strip().upper()
        filtered = filtered[filtered["risk_tier"].str.upper() == tier_upper]

    # 2. Filter by detector
    if detector:
        det_name = detector.strip().lower()
        detector_columns = {
            "isolation_forest": "if_flagged",
            "duplicate": "dup_flagged",
            "duplicate_detector": "dup_flagged",
            "benford": "ben_flagged",
            "benford_detector": "ben_flagged",
            "round_trip": "round_trip_flagged",
            "round_trip_detector": "round_trip_flagged",
            "backdated_entry": "backdated_entry_flagged",
            "backdated_entry_detector": "backdated_entry_flagged",
            "gst_mismatch": "gst_mismatch_flagged",
            "gst_mismatch_detector": "gst_mismatch_flagged",
            "month_end_spike": "month_end_spike_flagged",
            "month_end_spike_detector": "month_end_spike_flagged",
        }
        col = detector_columns.get(det_name)
        if col and col in filtered.columns:
            filtered = filtered[filtered[col] == True]

    # 3. Filter by account head
    if account_head:
        acct_target = account_head.strip().lower()
        filtered = filtered[filtered["account_head"].str.strip().str.lower() == acct_target]

    # Preserve the established source-order API by default. The frontend asks
    # explicitly for this audit worklist view, where stable secondary keys
    # make pagination reproducible when transactions share the same risk.
    sort_columns = [column for column in ("composite_score", "transaction_id") if column in filtered.columns]
    if ranked and sort_columns:
        ascending = [False if column == "composite_score" else True for column in sort_columns]
        filtered = filtered.sort_values(sort_columns, ascending=ascending, kind="stable")

    total_matching = len(filtered)
    paginated = filtered.iloc[offset : offset + limit]

    # Clean records for JSON serialization
    records = []
    for position, (_, row) in enumerate(paginated.iterrows(), start=offset + 1):
        rec = row.to_dict()
        for k, v in rec.items():
            if isinstance(v, (list, tuple, dict)):
                rec[k] = v
            elif isinstance(v, (np.floating, float)):
                rec[k] = round(float(v), 4) if math.isfinite(float(v)) else None
            elif pd.isna(v):
                rec[k] = None
            elif isinstance(v, (np.integer, int)):
                rec[k] = int(v)
            elif isinstance(v, (np.bool_, bool)):
                rec[k] = bool(v)
        if ranked:
            rec["rank"] = position
        records.append(rec)

    return {
        "session_id": sid,
        "total_matching": total_matching,
        "limit": limit,
        "offset": offset,
        "results": records,
    }


@router.get("/summary/{session_id}")
@router.get("/results/{session_id}/summary", include_in_schema=False)
async def get_summary_stats(session_id: str):
    """Retrieve high-level statistical summary metrics for a completed audit session."""
    sid = session_id.strip()
    try:
        results_df = load_results(sid)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis results for session '{sid}' not found.",
        )

    total_tx = len(results_df)
    if "is_flagged" in results_df.columns:
        flagged_mask = results_df["is_flagged"] == True
    else:
        flagged_mask = results_df["risk_tier"].isin(["HIGH", "MEDIUM"])

    high_count = int((results_df["risk_tier"] == "HIGH").sum())
    med_count = int((results_df["risk_tier"] == "MEDIUM").sum())
    low_count = int((results_df["risk_tier"] == "LOW").sum())

    # Invalid persisted data should produce an actionable HTTP error, not a
    # naked AssertionError/HTTP 500 with no context.
    if high_count + med_count + low_count != total_tx:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored analysis results contain an invalid risk tier.",
        )

    if_hits = int(results_df["if_flagged"].sum()) if "if_flagged" in results_df.columns else (
        int(results_df["isolation_forest_flagged"].sum()) if "isolation_forest_flagged" in results_df.columns else 0
    )
    dup_hits = int(results_df["dup_flagged"].sum()) if "dup_flagged" in results_df.columns else (
        int(results_df["duplicate_flagged"].sum()) if "duplicate_flagged" in results_df.columns else 0
    )
    ben_hits = int(results_df["ben_flagged"].sum()) if "ben_flagged" in results_df.columns else (
        int(results_df["benford_flagged"].sum()) if "benford_flagged" in results_df.columns else 0
    )
    extra_hits = {
        detector: int(results_df[column].sum()) if column in results_df.columns else 0
        for detector, column in {
            "round_trip_detector": "round_trip_flagged",
            "backdated_entry_detector": "backdated_entry_flagged",
            "gst_mismatch_detector": "gst_mismatch_flagged",
            "month_end_spike_detector": "month_end_spike_flagged",
        }.items()
    }
    flagged_amount = round(float(results_df[flagged_mask]["amount"].sum()), 2) if flagged_mask.any() else 0.0

    return {
        "session_id": sid,
        "total_transactions": total_tx,
        "flagged_transactions": int(flagged_mask.sum()),
        "high_risk_count": high_count,
        "medium_risk_count": med_count,
        "low_risk_count": low_count,
        "detector_counts": {
            "isolation_forest": if_hits,
            "duplicate": dup_hits,
            "benford": ben_hits,
            "duplicate_detector": dup_hits,
            "benford_detector": ben_hits,
            **extra_hits,
        },
        "total_amount_flagged": flagged_amount,
        "total_flagged_amount": flagged_amount,
    }

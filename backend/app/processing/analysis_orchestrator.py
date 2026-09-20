"""
Function 26: run_analysis

Master Analysis Orchestration Engine coordinating feature engineering,
multi-detector execution, SHAP explainability, risk aggregation, and results storage.
"""
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from backend.app.detectors.benford import BenfordDetector
from backend.app.detectors.duplicates import DuplicateDetector
from backend.app.detectors.pattern_detectors import (
    BackdatedEntryDetector,
    GSTMismatchDetector,
    MonthEndSpikeDetector,
    RoundTripDetector,
)
from backend.app.detectors.isolation_forest import (
    score_transactions,
    train_isolation_forest,
)
from backend.app.models.schemas import AnalysisResult, DetectionResult
from backend.app.processing.feature_engineering import engineer_features
from backend.app.scoring.explainer import explain_with_shap, generate_ml_explanation
from backend.app.scoring.risk_engine import RiskEngine
from backend.app.storage.session_store import (
    load_dataframe,
    save_results,
    set_session_status,
)


def _finite_number(value: Any) -> Any:
    """Return JSON-safe numeric evidence, preserving missing values as None."""
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def run_analysis(session_id: str) -> AnalysisResult:
    """Run analysis and always leave the session in a terminal state on error."""
    set_session_status(session_id, "running")
    try:
        return _run_analysis(session_id)
    except Exception:
        try:
            set_session_status(session_id, "failed")
        except Exception:
            pass
        raise


def _run_analysis(session_id: str) -> AnalysisResult:
    """
    Execute end-to-end anomaly detection and risk scoring on an uploaded session.

    Execution Pipeline:
    1. Load normalized/cleaned transaction DataFrame from session storage.
    2. Engineer numerical feature matrix (Function 15).
    3. Train and score using unsupervised Isolation Forest (Functions 16 & 17).
    4. Run Duplicate Detector (near-duplicate transaction clusters).
    5. Run Benford's Law Detector (first-digit distribution deviations).
    6. Aggregate multi-detector outputs into calibrated RiskScore records.
    7. Generate local SHAP explanations and CA-readable narratives for flagged transactions.
    8. Synthesize master results DataFrame and aggregate summary metrics.
    9. Persist results in session store and update lifecycle status to 'completed'.
    10. Return canonical AnalysisResult schema.

    Parameters
    ----------
    session_id : str
        Unique session identifier.

    Returns
    -------
    AnalysisResult
        Summary metrics and per-transaction results.

    Raises
    ------
    KeyError
        If session_id does not exist or has no stored data.
    ValueError
        If stored data is empty or corrupted.
    """
    df = load_dataframe(session_id)

    if df.empty:
        set_session_status(session_id, "failed")
        raise ValueError(f"Session '{session_id}' contains an empty DataFrame.")

    total_transactions = len(df)

    # A transaction ID is the public drill-down key.  Refuse ambiguous input
    # rather than silently overwriting one voucher leg with another.  The
    # upload pipeline assigns stable line suffixes to split Tally vouchers.
    tx_ids = df["transaction_id"].astype(str)
    if tx_ids.duplicated().any():
        duplicates = sorted(tx_ids[tx_ids.duplicated(keep=False)].unique().tolist())
        raise ValueError(f"Transaction IDs must be unique for analysis; duplicate IDs: {duplicates[:10]}")

    # 1. Feature Engineering (Function 15)
    features_df = engineer_features(df)

    # 2. Isolation Forest Training & Scoring (Functions 16 & 17)
    # Use contamination=0.05 (or auto handled internally for small datasets)
    if_model = train_isolation_forest(features_df, contamination=0.05, random_state=42)
    if_scores_df = score_transactions(if_model, features_df)

    # 3. Rule and statistical detectors
    detector_results = {
        "duplicate_detector": DuplicateDetector().detect(df),
        "benford_detector": BenfordDetector().detect(df),
        "round_trip_detector": RoundTripDetector().detect(df),
        "backdated_entry_detector": BackdatedEntryDetector().detect(df),
        "gst_mismatch_detector": GSTMismatchDetector().detect(df),
        "month_end_spike_detector": MonthEndSpikeDetector().detect(df),
    }

    # 5. Build detection results index by transaction_id
    all_detections_by_tx: Dict[str, List[DetectionResult]] = {
        str(tx_id): [] for tx_id in df["transaction_id"]
    }

    # Add Isolation Forest results
    for _, row in if_scores_df.iterrows():
        tx_id = str(row["transaction_id"])
        det = DetectionResult(
            transaction_id=tx_id,
            detector_name="isolation_forest",
            is_flagged=bool(row["is_flagged"]),
            score=float(row["score"]),
            reason=str(row["reason"]),
            metadata=dict(row["metadata"]),
        )
        all_detections_by_tx[tx_id].append(det)

    # Add all rule/statistical results
    for detector_results_list in detector_results.values():
        for det in detector_results_list:
            all_detections_by_tx[det.transaction_id].append(det)

    # 6. Evaluate Risk Engine (Member 3)
    risk_engine = RiskEngine()
    risk_scores = {
        tx_id: risk_engine.evaluate_transaction(tx_id, dets)
        for tx_id, dets in all_detections_by_tx.items()
    }

    # 7. Generate SHAP & ML Explanations (Functions 18 & 19)
    ml_explanations: Dict[str, str] = {}
    shap_top_features: Dict[str, List[str]] = {}
    for tx_id, r_score in risk_scores.items():
        # Generate explanations for flagged / elevated risk or if IF scored high
        tx_meta = df[tx_ids == tx_id].iloc[0]
        try:
            shap_res = explain_with_shap(if_model, features_df, tx_id)
            explanation = generate_ml_explanation(shap_res, tx_meta)
            shap_top_features[tx_id] = list(shap_res.get("top_features", []))
        except Exception:
            explanation = f"Transaction {tx_id} exhibits standard behavioral patterns."
            shap_top_features[tx_id] = []
        ml_explanations[tx_id] = explanation

    # 8. Merge into Master Results Table
    results_rows: List[Dict[str, Any]] = []
    high_count = 0
    med_count = 0
    low_count = 0
    detector_hit_counts = {"isolation_forest": 0, **{name: 0 for name in detector_results}}
    total_flagged_amount = 0.0

    # Create fast lookups
    if_scores_by_id = {str(r["transaction_id"]): r for _, r in if_scores_df.iterrows()}
    detector_by_id = {
        name: {d.transaction_id: d for d in detector_results_list}
        for name, detector_results_list in detector_results.items()
    }

    for _, row in df.iterrows():
        tx_id = str(row["transaction_id"])
        amt = float(row.get("amount", 0.0))
        r_score = risk_scores[tx_id]
        if_res = if_scores_by_id.get(tx_id, {})
        dup_res = detector_by_id["duplicate_detector"].get(tx_id)
        ben_res = detector_by_id["benford_detector"].get(tx_id)
        extra_res = {
            name: detector_by_id[name].get(tx_id)
            for name in detector_results
            if name not in ("duplicate_detector", "benford_detector")
        }
        detector_evidence = {
            "isolation_forest": dict(if_res.get("metadata", {})),
            "duplicate": dict(dup_res.metadata) if dup_res else {},
            "benford": dict(ben_res.metadata) if ben_res else {},
            **{
                name.removesuffix("_detector"): dict(detector_result.metadata) if detector_result else {}
                for name, detector_result in extra_res.items()
            },
        }

        # Risk tier accounting
        tier = r_score.risk_tier
        if tier == "HIGH":
            high_count += 1
            total_flagged_amount += amt
        elif tier == "MEDIUM":
            med_count += 1
            total_flagged_amount += amt
        else:
            low_count += 1

        if if_res.get("is_flagged"):
            detector_hit_counts["isolation_forest"] += 1
        if dup_res and dup_res.is_flagged:
            detector_hit_counts["duplicate_detector"] += 1
        if ben_res and ben_res.is_flagged:
            detector_hit_counts["benford_detector"] += 1
        for name, detector_result in extra_res.items():
            if detector_result and detector_result.is_flagged:
                detector_hit_counts[name] += 1

        description = row.get("description", row.get("narration"))
        reference_no = row.get("reference_no")
        description = None if description is None or pd.isna(description) else str(description)
        reference_no = None if reference_no is None or pd.isna(reference_no) else str(reference_no)

        results_rows.append({
            "transaction_id": tx_id,
            "entry_date": str(row.get("entry_date", "")),
            "account_head": str(row.get("account_head", "")),
            "counterparty_name": str(row.get("counterparty_name", "")),
            "amount": amt,
            "debit_credit": str(row.get("debit_credit", "")),
            "is_flagged": bool(tier in ["HIGH", "MEDIUM"]),
            "isolation_forest_score": float(if_res.get("score", 0.0)),
            "isolation_forest_flagged": bool(if_res.get("is_flagged", False)),
            "if_score": float(if_res.get("score", 0.0)),
            "if_flagged": bool(if_res.get("is_flagged", False)),
            "duplicate_score": float(dup_res.score if dup_res else 0.0),
            "duplicate_flagged": bool(dup_res.is_flagged if dup_res else False),
            "dup_score": float(dup_res.score if dup_res else 0.0),
            "dup_flagged": bool(dup_res.is_flagged if dup_res else False),
            "benford_score": float(ben_res.score if ben_res else 0.0),
            "benford_flagged": bool(ben_res.is_flagged if ben_res else False),
            "ben_score": float(ben_res.score if ben_res else 0.0),
            "ben_flagged": bool(ben_res.is_flagged if ben_res else False),
            "round_trip_score": float(extra_res["round_trip_detector"].score if extra_res.get("round_trip_detector") else 0.0),
            "round_trip_flagged": bool(extra_res["round_trip_detector"].is_flagged if extra_res.get("round_trip_detector") else False),
            "backdated_entry_score": float(extra_res["backdated_entry_detector"].score if extra_res.get("backdated_entry_detector") else 0.0),
            "backdated_entry_flagged": bool(extra_res["backdated_entry_detector"].is_flagged if extra_res.get("backdated_entry_detector") else False),
            "gst_mismatch_score": float(extra_res["gst_mismatch_detector"].score if extra_res.get("gst_mismatch_detector") else 0.0),
            "gst_mismatch_flagged": bool(extra_res["gst_mismatch_detector"].is_flagged if extra_res.get("gst_mismatch_detector") else False),
            "month_end_spike_score": float(extra_res["month_end_spike_detector"].score if extra_res.get("month_end_spike_detector") else 0.0),
            "month_end_spike_flagged": bool(extra_res["month_end_spike_detector"].is_flagged if extra_res.get("month_end_spike_detector") else False),
            "composite_score": r_score.composite_score,
            "risk_tier": tier,
            "contributing_detectors": r_score.contributing_detectors,
            "top_reason": r_score.top_reason,
            "detector_evidence": detector_evidence,
            "ml_explanation": ml_explanations.get(tx_id, ""),
            "shap_top_features": shap_top_features.get(tx_id, []),
            "reference_no": reference_no,
            "description": description,
            "source_transaction_id": (
                None if row.get("source_transaction_id") is None or pd.isna(row.get("source_transaction_id"))
                else str(row.get("source_transaction_id"))
            ),
            "currency": (
                None if row.get("currency") is None or pd.isna(row.get("currency"))
                else str(row.get("currency"))
            ),
            "posting_timestamp": (
                None if row.get("posting_timestamp") is None or pd.isna(row.get("posting_timestamp"))
                else str(row.get("posting_timestamp"))
            ),
            "taxable_amount": _finite_number(row.get("taxable_amount")),
            "gst_amount": _finite_number(row.get("gst_amount")),
            "gst_rate": _finite_number(row.get("gst_rate")),
        })

    results_df = pd.DataFrame(results_rows)

    summary_metrics = {
        "total_transactions": total_transactions,
        "flagged_transactions": high_count + med_count,
        "high_risk_count": high_count,
        "medium_risk_count": med_count,
        "low_risk_count": low_count,
        "detector_counts": detector_hit_counts,
        "total_flagged_amount": round(total_flagged_amount, 2),
    }

    # 9. Persist results to session store
    save_results(session_id, results_df, summary=summary_metrics)

    return AnalysisResult(
        session_id=session_id,
        total_transactions=total_transactions,
        flagged_transactions=high_count + med_count,
        summary=summary_metrics,
        results=results_rows,
    )

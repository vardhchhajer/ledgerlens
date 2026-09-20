"""
Risk Engine for Financial Audit Anomaly Detection.

Aggregates individual detector findings into a normalized composite risk score and risk tier.
Conforms strictly to the RiskScore schema and canonical tier thresholds.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from backend.app.detectors.base import DetectionResult
from backend.app.models.schemas import RiskScore


class RiskEngine:
    """
    Synthesizes multiple detector outputs per transaction into a unified RiskScore.
    """
    HIGH_THRESHOLD = 0.70
    MEDIUM_THRESHOLD = 0.40

    @classmethod
    def calculate_risk_tier(cls, composite_score: float) -> str:
        """
        Classify composite score into canonical risk tier:
        - HIGH: >= 0.70
        - MEDIUM: >= 0.40 and < 0.70
        - LOW: < 0.40
        """
        if composite_score >= cls.HIGH_THRESHOLD:
            return "HIGH"
        elif composite_score >= cls.MEDIUM_THRESHOLD:
            return "MEDIUM"
        else:
            return "LOW"

    @classmethod
    def aggregate_transaction_scores(
        cls,
        transaction_id: str,
        detection_results: List[DetectionResult],
    ) -> RiskScore:
        """
        Compute composite risk for a single transaction given its detector findings.
        """
        if not detection_results:
            return RiskScore(
                transaction_id=str(transaction_id),
                composite_score=0.0,
                risk_tier="LOW",
                contributing_detectors=[],
                top_reason="No anomalies identified across evaluated audit dimensions.",
            )

        # Extract scores, flags, and reasons
        scores = [float(res.score) for res in detection_results]
        max_score = max(scores)
        sum_scores = sum(scores)
        other_scores = sum_scores - max_score

        # Composite score: dominated by highest detector finding, boosted by secondary confirmations
        composite = min(1.0, max_score + 0.20 * other_scores)
        composite = round(float(np.clip(composite, 0.0, 1.0)), 4)

        risk_tier = cls.calculate_risk_tier(composite)

        # Find contributing detectors (flagged or score >= 0.50)
        contributing = [
            res.detector_name for res in detection_results
            if res.is_flagged or res.score >= 0.50
        ]

        # Top reason from highest scoring detector
        best_detector = max(detection_results, key=lambda r: r.score)
        if best_detector.score >= 0.40:
            top_reason = best_detector.reason
        else:
            top_reason = "Transaction parameters conform to expected baseline variance."

        return RiskScore(
            transaction_id=str(transaction_id),
            composite_score=composite,
            risk_tier=risk_tier,
            contributing_detectors=contributing,
            top_reason=top_reason,
        )

    evaluate_transaction = aggregate_transaction_scores

    @classmethod
    def evaluate_all(
        cls,
        detection_results: List[DetectionResult],
    ) -> Dict[str, RiskScore]:
        """
        Group all detector outputs by transaction_id and evaluate risk scores.
        """
        by_tx: Dict[str, List[DetectionResult]] = {}
        for res in detection_results:
            tid = str(res.transaction_id)
            if tid not in by_tx:
                by_tx[tid] = []
            by_tx[tid].append(res)

        return {
            tid: cls.aggregate_transaction_scores(tid, results)
            for tid, results in by_tx.items()
        }

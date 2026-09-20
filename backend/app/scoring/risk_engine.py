"""Member 3: Composite Risk Aggregation Engine (Interface stub for initial base)."""
from __future__ import annotations
import pandas as pd
from backend.app.models.schemas import DetectionResult, RiskScore

def compute_risk_scores(df: pd.DataFrame, detections: list[DetectionResult]) -> list[RiskScore]:
    """Base risk aggregation interface."""
    return [
        RiskScore(
            transaction_id=str(row["transaction_id"]),
            composite_score=0.0,
            risk_tier="LOW",
            contributing_detectors=[],
            top_reason="Standard routine transaction with no flagged anomalies."
        )
        for _, row in df.iterrows()
    ]

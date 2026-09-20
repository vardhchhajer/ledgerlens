"""Member 2 Adapter: Benford's Law Detector (Interface stub for initial base)."""
from __future__ import annotations
import pandas as pd
from backend.app.models.schemas import DetectionResult

def detect_benford_anomalies(df: pd.DataFrame) -> list[DetectionResult]:
    """Base detector interface."""
    return []

def calculate_benford_distribution(df: pd.DataFrame) -> dict:
    return {"digits": list(range(1, 10)), "expected": [], "observed": []}

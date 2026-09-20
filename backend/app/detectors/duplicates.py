"""Member 2 Adapter: Duplicate Transaction Detector (Interface stub for initial base)."""
from __future__ import annotations
import pandas as pd
from backend.app.models.schemas import DetectionResult

def detect_duplicates(df: pd.DataFrame) -> list[DetectionResult]:
    """Base detector interface."""
    return []

def find_exact_duplicates(df: pd.DataFrame) -> list[dict]:
    return []

def find_near_duplicates(df: pd.DataFrame, amount_tol: float = 0.0, date_window_days: int = 3) -> list[dict]:
    return []

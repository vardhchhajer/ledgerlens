"""
Member 2 Adapter: Duplicate Transaction Detector

Identifies suspicious near-duplicate transactions (same amount and counterparty
within a short temporal proximity) conforming to the canonical DetectionResult contract.
"""
from typing import Any, Dict, List, Optional
from bisect import bisect_left, bisect_right
import numpy as np
import pandas as pd

from backend.app.detectors.base import BaseDetector
from backend.app.models.schemas import DetectionResult


class DuplicateDetector(BaseDetector):
    """
    Detects potential duplicate postings and recurring identical transfers
    sharing identical amounts, counterparties, and close date timestamps.
    """

    def __init__(self, time_window_days: int = 7, **kwargs):
        self.time_window_days = time_window_days

    @property
    def name(self) -> str:
        return "duplicate"

    def detect(self, df: pd.DataFrame, window_days: Optional[int] = None, **kwargs) -> List[DetectionResult]:
        """
        Run duplicate detection on cleaned transactions.
        """
        days = window_days if window_days is not None else self.time_window_days
        if df.empty:
            return []

        df_work = df.copy()
        df_work["_row_number"] = np.arange(len(df_work))
        df_work["_party_key"] = df_work["counterparty_name"].astype(str).str.strip().str.upper()
        df_work["_amount_key"] = pd.to_numeric(df_work["amount"], errors="coerce")
        df_work["_date_key"] = pd.to_datetime(df_work["entry_date"], errors="coerce")
        matches: dict[int, list[str]] = {int(i): [] for i in df_work["_row_number"]}

        # Grouping reduces the search to same-party/same-amount clusters.  A
        # sorted sliding window/search is O(N log N), avoiding the previous
        # full-table scan inside every row (O(N²)).
        valid = df_work[
            df_work["_party_key"].ne("")
            & df_work["_party_key"].ne("UNKNOWN")
            & df_work["_amount_key"].gt(0)
            & df_work["_date_key"].notna()
        ]
        window_ns = pd.Timedelta(days=int(days)).value
        for (_, _), group in valid.groupby(["_party_key", "_amount_key"], sort=False):
            group = group.sort_values(["_date_key", "_row_number"])
            date_values = [value.value for value in group["_date_key"]]
            row_values = list(group["_row_number"])
            tx_values = [str(value) for value in group["transaction_id"]]
            for pos, current_ns in enumerate(date_values):
                lo = bisect_left(date_values, current_ns - window_ns)
                hi = bisect_right(date_values, current_ns + window_ns)
                nearby = [tx_values[i] for i in range(lo, hi) if i != pos]
                matches[int(row_values[pos])] = nearby[:5]

        results: List[DetectionResult] = []
        for _, row in df_work.iterrows():
            nearby = matches[int(row["_row_number"])]
            amt = float(row["_amount_key"]) if pd.notna(row["_amount_key"]) else 0.0
            results.append(DetectionResult(
                transaction_id=str(row["transaction_id"]),
                detector_name=self.name,
                is_flagged=bool(nearby),
                score=0.90 if len(nearby) == 1 else (0.95 if nearby else 0.0),
                reason=(
                    f"Identical amount of {amt:,.2f} with '{row.get('counterparty_name')}' found in {len(nearby)} other transaction(s): {', '.join(nearby)}."
                    if nearby else "No duplicate transaction pattern detected."
                ),
                metadata={"duplicate_matches": nearby, "match_count": len(nearby)},
            ))
        return results

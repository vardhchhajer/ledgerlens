"""Rule-based audit detectors for patterns that need accounting context.

These detectors deliberately return evidence and a review priority, not an
assertion that a transaction is improper.  They are complementary to the
statistical detectors and remain safe when the relevant source columns are
absent: a detector then returns neutral results rather than inventing data.
"""
from bisect import bisect_left, bisect_right
from typing import List

import numpy as np
import pandas as pd

from backend.app.detectors.base import BaseDetector
from backend.app.models.schemas import DetectionResult


def _neutral_results(df: pd.DataFrame, detector: str, reason: str) -> List[DetectionResult]:
    return [
        DetectionResult(
            transaction_id=str(tx_id),
            detector_name=detector,
            is_flagged=False,
            score=0.0,
            reason=reason,
            metadata={},
        )
        for tx_id in df["transaction_id"]
    ]


class RoundTripDetector(BaseDetector):
    """Find same-party, same-value debit/credit reversals close in time."""

    def __init__(self, time_window_days: int = 30, **kwargs):
        self.time_window_days = time_window_days

    @property
    def name(self) -> str:
        return "round_trip"

    def detect(self, df: pd.DataFrame, **kwargs) -> List[DetectionResult]:
        required = {"transaction_id", "entry_date", "amount", "counterparty_name", "debit_credit"}
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
        if df.empty:
            return []
        if not required.issubset(df.columns):
            return _neutral_results(df, self.name, "Round-trip review unavailable: directional counterparty data is missing.")

        work = df.copy()
        work["_row"] = np.arange(len(work))
        work["_party"] = work["counterparty_name"].astype(str).str.strip().str.upper()
        work["_amount"] = pd.to_numeric(work["amount"], errors="coerce").abs()
        work["_date"] = pd.to_datetime(work["entry_date"], errors="coerce")
        work["_direction"] = work["debit_credit"].astype(str).str.strip().str.upper()
        matches: dict[int, list[str]] = {int(i): [] for i in work["_row"]}
        days = int(kwargs.get("window_days", self.time_window_days))

        valid = work[(work["_party"] != "") & (work["_party"] != "UNKNOWN") & work["_amount"].gt(0) & work["_date"].notna()]
        for (_, amount), group in valid.groupby(["_party", "_amount"], sort=False):
            group = group.sort_values(["_date", "_row"])
            date_values = [value.value for value in group["_date"]]
            row_values = list(group["_row"])
            directions = list(group["_direction"])
            ids = [str(value) for value in group["transaction_id"]]
            window = pd.Timedelta(days=days).value
            for pos, current_ns in enumerate(date_values):
                lo = bisect_left(date_values, current_ns - window)
                hi = bisect_right(date_values, current_ns + window)
                opposite = [
                    ids[i] for i in range(lo, hi)
                    if i != pos and directions[i] != directions[pos]
                ]
                if opposite:
                    matches[int(row_values[pos])] = opposite[:5]

        results = []
        for _, row in work.iterrows():
            row_no = int(row["_row"])
            nearby = matches[row_no]
            flagged = bool(nearby)
            results.append(DetectionResult(
                transaction_id=str(row["transaction_id"]),
                detector_name=self.name,
                is_flagged=flagged,
                score=0.90 if len(nearby) == 1 else (0.95 if nearby else 0.0),
                reason=(
                    f"Same-party debit/credit reversal of {float(row['_amount']):,.2f} found nearby: {', '.join(nearby)}."
                    if flagged else "No close same-party debit/credit reversal detected."
                ),
                metadata={"matching_transaction_ids": nearby, "match_count": len(nearby)},
            ))
        return results


class BackdatedEntryDetector(BaseDetector):
    """Flag entries posted materially after their accounting entry date."""

    def __init__(self, threshold_days: int = 7, **kwargs):
        self.threshold_days = threshold_days

    @property
    def name(self) -> str:
        return "backdated_entry"

    def detect(self, df: pd.DataFrame, **kwargs) -> List[DetectionResult]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
        if df.empty:
            return []
        if "entry_date" not in df.columns or "posting_timestamp" not in df.columns:
            return _neutral_results(df, self.name, "Backdating review unavailable: posting timestamp is not present.")

        entry = pd.to_datetime(df["entry_date"], errors="coerce")
        posted = pd.to_datetime(df["posting_timestamp"], errors="coerce")
        delays = (posted - entry).dt.total_seconds() / 86400.0
        threshold = float(kwargs.get("threshold_days", self.threshold_days))
        results = []
        for tx_id, delay in zip(df["transaction_id"], delays):
            delay_value = float(delay) if pd.notna(delay) else 0.0
            flagged = bool(pd.notna(delay) and delay_value > threshold)
            score = min(1.0, 0.65 + min(delay_value - threshold, 12.0) * 0.02) if flagged else 0.0
            results.append(DetectionResult(
                transaction_id=str(tx_id),
                detector_name=self.name,
                is_flagged=flagged,
                score=round(score, 4),
                reason=(
                    f"Posting timestamp is {delay_value:.1f} days after the accounting entry date."
                    if flagged else "No material posting delay detected."
                ),
                metadata={"posting_delay_days": round(delay_value, 2) if pd.notna(delay) else None},
            ))
        return results


class GSTMismatchDetector(BaseDetector):
    """Compare reported GST with taxable base and reported GST rate."""

    @property
    def name(self) -> str:
        return "gst_mismatch"

    def detect(self, df: pd.DataFrame, **kwargs) -> List[DetectionResult]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
        if df.empty:
            return []
        base_col = next((c for c in ("taxable_amount", "base_amount", "assessable_value") if c in df.columns), None)
        gst_col = next((c for c in ("gst_amount", "tax_amount") if c in df.columns), None)
        rate_col = next((c for c in ("gst_rate", "tax_rate") if c in df.columns), None)
        if not (base_col and gst_col and rate_col):
            return _neutral_results(df, self.name, "GST review unavailable: taxable base, GST amount, or GST rate is missing.")

        base = pd.to_numeric(df[base_col], errors="coerce")
        gst = pd.to_numeric(df[gst_col], errors="coerce")
        rate = pd.to_numeric(df[rate_col], errors="coerce")
        expected = base * rate / 100.0
        tolerance = float(kwargs.get("relative_tolerance", 0.05))
        results = []
        for tx_id, actual, expected_value, base_value, rate_value in zip(df["transaction_id"], gst, expected, base, rate):
            usable = all(pd.notna(v) and np.isfinite(float(v)) for v in (actual, expected_value, base_value, rate_value))
            difference = abs(float(actual) - float(expected_value)) if usable else 0.0
            allowed = max(1.0, abs(float(expected_value)) * tolerance) if usable else float("inf")
            flagged = bool(usable and difference > allowed)
            score = min(1.0, 0.75 + min(difference / max(abs(float(expected_value)), 1.0), 1.0) * 0.25) if flagged else 0.0
            results.append(DetectionResult(
                transaction_id=str(tx_id), detector_name=self.name, is_flagged=flagged,
                score=round(score, 4),
                reason=(
                    f"Reported GST {float(actual):,.2f} differs from expected {float(expected_value):,.2f} at {float(rate_value):.2f}%."
                    if flagged else "Reported GST is within the configured tolerance, or GST fields are unavailable."
                ),
                metadata={"expected_gst": round(float(expected_value), 2) if usable else None, "difference": round(difference, 2) if usable else None},
            ))
        return results


class MonthEndSpikeDetector(BaseDetector):
    """Find unusually large entries posted at month end for an account."""

    def __init__(self, multiple: float = 2.0, minimum_history: int = 3, **kwargs):
        self.multiple = multiple
        self.minimum_history = minimum_history

    @property
    def name(self) -> str:
        return "month_end_spike"

    def detect(self, df: pd.DataFrame, **kwargs) -> List[DetectionResult]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
        if df.empty:
            return []
        required = {"transaction_id", "entry_date", "amount", "account_head"}
        if not required.issubset(df.columns):
            return _neutral_results(df, self.name, "Month-end review unavailable: date, account, or amount is missing.")

        amounts = pd.to_numeric(df["amount"], errors="coerce").abs()
        dates = pd.to_datetime(df["entry_date"], errors="coerce")
        accounts = df["account_head"].astype(str).str.strip().str.upper()
        row_numbers = pd.Series(np.arange(len(df)), index=df.index)
        multiple = float(kwargs.get("multiple", self.multiple))
        history = int(kwargs.get("minimum_history", self.minimum_history))
        results = []
        for i, tx_id in enumerate(df["transaction_id"]):
            account_history = amounts[
                (accounts == accounts.iloc[i]) & row_numbers.ne(i) & dates.notna()
            ]
            current = amounts.iloc[i]
            baseline = float(account_history.median()) if len(account_history) else 0.0
            is_end = bool(pd.notna(dates.iloc[i]) and dates.iloc[i].is_month_end)
            flagged = bool(is_end and len(account_history) >= history and pd.notna(current) and baseline > 0 and float(current) >= baseline * multiple)
            score = min(1.0, 0.70 + min(float(current) / baseline / max(multiple, 1.0) - 1.0, 1.0) * 0.30) if flagged else 0.0
            results.append(DetectionResult(
                transaction_id=str(tx_id), detector_name=self.name, is_flagged=flagged,
                score=round(score, 4),
                reason=(f"Month-end amount {float(current):,.2f} is at least {multiple:.1f}x the account median {baseline:,.2f}." if flagged else "No material month-end spike detected."),
                metadata={"account_median": round(baseline, 2), "is_month_end": is_end},
            ))
        return results

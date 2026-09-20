"""
Benford's Law and Numerical Distribution Anomaly Detector.

Analyzes first-digit distribution and round-number anomalies in transaction amounts.
Conforms strictly to BaseDetector and DetectionResult contract.
"""
import math
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from backend.app.detectors.base import BaseDetector, DetectionResult


# Theoretical Benford's Law probabilities for first digits 1..9
BENFORD_PROBABILITIES: Dict[int, float] = {
    d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)
}


def extract_leading_digit(amount: float) -> Optional[int]:
    """
    Extract the first non-zero digit of an amount.
    Returns None if amount is 0, NaN, or non-positive.
    """
    if amount is None or pd.isna(amount):
        return None
    try:
        val = abs(float(amount))
    except (ValueError, TypeError):
        return None

    if val == 0:
        return None

    # Convert to string and find first digit 1-9
    s = f"{val:.10f}".replace(".", "").lstrip("0")
    if s and s[0].isdigit():
        d = int(s[0])
        if 1 <= d <= 9:
            return d
    return None


def is_round_number(amount: float) -> bool:
    """
    Check if an amount is suspiciously round (e.g. 10000, 50000, 100000).
    """
    try:
        val = abs(float(amount))
    except (ValueError, TypeError):
        return False

    if val < 1000:
        return False

    # Check if multiple of 1,000, 5,000, 10,000, etc.
    return (val % 1000 == 0) or (val % 500 == 0 and val >= 5000)


class BenfordDetector(BaseDetector):
    """
    Evaluates conformity of transaction amounts to Benford's Law
    and flags unnatural digit spikes and round amounts.
    """
    @property
    def name(self) -> str:
        return "benford"

    def detect(self, df: pd.DataFrame, features_df: Optional[pd.DataFrame] = None) -> List[DetectionResult]:
        """
        Run Benford and numerical pattern analysis.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

        if df.empty:
            return []

        if "transaction_id" not in df.columns or "amount" not in df.columns:
            raise ValueError("DataFrame must contain 'transaction_id' and 'amount' columns.")

        n_total = len(df)
        digits = [extract_leading_digit(amt) for amt in df["amount"]]

        # Calculate empirical digit counts
        valid_digits = [d for d in digits if d is not None]
        digit_counts: Dict[int, int] = {d: 0 for d in range(1, 10)}
        for d in valid_digits:
            digit_counts[d] += 1

        n_valid = len(valid_digits)
        empirical_probs: Dict[int, float] = {}
        digit_ratios: Dict[int, float] = {}

        if n_valid >= 10:
            for d in range(1, 10):
                p_emp = digit_counts[d] / n_valid
                p_ben = BENFORD_PROBABILITIES[d]
                empirical_probs[d] = p_emp
                # Ratio of observed to expected
                digit_ratios[d] = p_emp / p_ben if p_ben > 0 else 1.0
        else:
            for d in range(1, 10):
                empirical_probs[d] = BENFORD_PROBABILITIES[d]
                digit_ratios[d] = 1.0

        results: List[DetectionResult] = []

        for tid, amt, d in zip(df["transaction_id"], df["amount"], digits):
            score = 0.0
            reasons = []
            flagged = False

            if d is not None and n_valid >= 10:
                ratio = digit_ratios.get(d, 1.0)
                # Benford violation when digit frequency exceeds 2x expected
                if ratio >= 2.2 and d >= 5:
                    score += 0.55
                    reasons.append(f"Leading digit {d} is over-represented ({ratio:.1f}x expected frequency)")
                elif ratio >= 1.8:
                    score += 0.35
                    reasons.append(f"Leading digit {d} deviates from Benford baseline ({ratio:.1f}x expected)")

            # Check round numbers
            if is_round_number(amt):
                score += 0.40
                reasons.append(f"Suspiciously round transaction amount (₹{float(amt):,.2f})")

            final_score = float(np.clip(score, 0.0, 1.0))
            is_flag = final_score >= 0.65

            if not reasons:
                reasons_text = f"Leading digit {d or 'N/A'} conforms to expected numerical distribution"
            else:
                reasons_text = "; ".join(reasons)

            results.append(DetectionResult(
                transaction_id=str(tid),
                detector_name=self.name,
                is_flagged=is_flag,
                score=round(final_score, 4),
                reason=reasons_text,
                metadata={
                    "leading_digit": d,
                    "is_round": is_round_number(amt),
                    "digit_ratio_to_benford": round(digit_ratios.get(d, 1.0), 3) if d else None,
                },
            ))

        return results

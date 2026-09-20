"""
Feature Engineering Module for Financial Audit Anomaly Detection.

Transforms cleaned canonical transactions and behavioral baselines into
a deterministic, machine-learning-ready numerical feature matrix.
"""
from typing import List
import numpy as np
import pandas as pd

from backend.app.ingestion.loaders import (
    compute_account_pair_frequency,
    compute_vendor_baseline,
)

# 17 numerical model feature columns consumed by downstream ML estimators (e.g. Isolation Forest)
MODEL_FEATURE_COLUMNS: List[str] = [
    "amount",
    "log_amount",
    "is_debit",
    "entry_year",
    "entry_month",
    "entry_day",
    "entry_dayofweek",
    "is_month_end",
    "has_vendor_baseline",
    "vendor_transaction_count",
    "vendor_mean_amount",
    "vendor_median_amount",
    "vendor_std_amount",
    "amount_to_vendor_mean_ratio",
    "amount_to_vendor_median_ratio",
    "vendor_amount_zscore",
    "pair_transaction_count",
]

# Complete schema returned by engineer_features (metadata identity + model features)
ALL_FEATURE_COLUMNS: List[str] = ["transaction_id"] + MODEL_FEATURE_COLUMNS

REQUIRED_INPUT_COLUMNS: List[str] = [
    "transaction_id",
    "entry_date",
    "account_head",
    "counterparty_name",
    "amount",
    "debit_credit",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Synthesize ML-ready numerical feature matrix from cleaned transaction data.

    Enriches transactions with temporal features, vendor-relative statistics
    (from Function 13), and account-pair frequency (from Function 14).

    Guarantees:
    - Exactly 18 output columns (1 transaction_id metadata + 17 numerical features).
    - 100% finite numerical features (no inf, -inf, or NaN).
    - Neutral imputation for missing or 'Unknown' counterparty baselines.
    - Zero mutation of the input DataFrame.
    - Deterministic output.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame containing required canonical fields.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['transaction_id'] + MODEL_FEATURE_COLUMNS.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If any required column is missing from df.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    for col in REQUIRED_INPUT_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"DataFrame missing required column: '{col}'")

    if df.empty:
        empty_df = pd.DataFrame(columns=ALL_FEATURE_COLUMNS)
        return empty_df.astype({
            "transaction_id": "object",
            "amount": "float64",
            "log_amount": "float64",
            "is_debit": "int64",
            "entry_year": "int64",
            "entry_month": "int64",
            "entry_day": "int64",
            "entry_dayofweek": "int64",
            "is_month_end": "int64",
            "has_vendor_baseline": "int64",
            "vendor_transaction_count": "int64",
            "vendor_mean_amount": "float64",
            "vendor_median_amount": "float64",
            "vendor_std_amount": "float64",
            "amount_to_vendor_mean_ratio": "float64",
            "amount_to_vendor_median_ratio": "float64",
            "vendor_amount_zscore": "float64",
            "pair_transaction_count": "int64",
        })

    # Prepare result DataFrame with transaction_id preserved for traceability
    res = pd.DataFrame({"transaction_id": df["transaction_id"].astype(str).values})

    # 1. Amount features
    raw_amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).values
    res["amount"] = raw_amount.astype("float64")
    res["log_amount"] = np.log1p(np.maximum(0.0, raw_amount)).astype("float64")

    # 2. Debit / Credit binary encoding (Dr = 1, Cr = 0)
    dc_series = df["debit_credit"].astype(str).str.strip().str.upper()
    res["is_debit"] = np.where(dc_series == "DR", 1, 0).astype("int64")

    # 3. Temporal calendar features
    entry_dt = pd.to_datetime(df["entry_date"], errors="coerce")
    res["entry_year"] = entry_dt.dt.year.fillna(2025).astype("int64")
    res["entry_month"] = entry_dt.dt.month.fillna(1).astype("int64")
    res["entry_day"] = entry_dt.dt.day.fillna(1).astype("int64")
    res["entry_dayofweek"] = entry_dt.dt.dayofweek.fillna(0).astype("int64")
    res["is_month_end"] = entry_dt.dt.is_month_end.fillna(False).astype("int64")

    # 4. Behavioral Vendor Baseline (Function 13 integration)
    vendor_baseline = compute_vendor_baseline(df)

    df_index_tracker = pd.DataFrame({
        "_row_id": np.arange(len(df)),
        "counterparty_name": df["counterparty_name"].values,
        "account_head": df["account_head"].values,
        "amount": raw_amount,
    })

    merged_vendor = df_index_tracker.merge(
        vendor_baseline,
        on="counterparty_name",
        how="left"
    ).sort_values("_row_id").reset_index(drop=True)

    has_vendor = merged_vendor["transaction_count"].notna().values
    res["has_vendor_baseline"] = np.where(has_vendor, 1, 0).astype("int64")
    res["vendor_transaction_count"] = merged_vendor["transaction_count"].fillna(0).astype("int64")

    # Impute missing vendor mean/median to current transaction amount (produces neutral 1.0 ratio)
    v_mean = np.where(has_vendor, merged_vendor["mean_amount"].values, raw_amount)
    v_median = np.where(has_vendor, merged_vendor["median_amount"].values, raw_amount)
    v_std = np.where(has_vendor, merged_vendor["std_amount"].fillna(0.0).values, 0.0)

    res["vendor_mean_amount"] = v_mean.astype("float64")
    res["vendor_median_amount"] = v_median.astype("float64")
    res["vendor_std_amount"] = v_std.astype("float64")

    # 5. Relative deviation ratios
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_ratio = np.where(
            v_mean > 0,
            raw_amount / v_mean,
            np.where(raw_amount == 0, 1.0, 0.0)
        )
        res["amount_to_vendor_mean_ratio"] = mean_ratio.astype("float64")

        median_ratio = np.where(
            v_median > 0,
            raw_amount / v_median,
            np.where(raw_amount == 0, 1.0, 0.0)
        )
        res["amount_to_vendor_median_ratio"] = median_ratio.astype("float64")

        # Vendor amount z-score (neutral 0.0 when std <= 0 or unavailable)
        zscore = np.where(
            v_std > 0,
            (raw_amount - v_mean) / v_std,
            0.0
        )
        res["vendor_amount_zscore"] = zscore.astype("float64")

    # 6. Account-Pair Frequency (Function 14 integration)
    pair_freq = compute_account_pair_frequency(df)

    merged_pair = df_index_tracker.merge(
        pair_freq,
        on=["account_head", "counterparty_name"],
        how="left"
    ).sort_values("_row_id").reset_index(drop=True)

    res["pair_transaction_count"] = merged_pair["pair_transaction_count"].fillna(0).astype("int64")

    # 7. Strict numerical sanity check (prevent any inf, -inf, or NaN)
    for col in MODEL_FEATURE_COLUMNS:
        res[col] = np.nan_to_num(res[col].values, nan=0.0, posinf=0.0, neginf=0.0)

    return res[ALL_FEATURE_COLUMNS].reset_index(drop=True)

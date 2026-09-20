"""Transparent, deterministic account and counterparty audit roll-ups."""

from __future__ import annotations

from typing import Any

import pandas as pd


DETECTOR_COLUMNS = {
    "isolation_forest": "if_flagged",
    "duplicate": "dup_flagged",
    "benford": "ben_flagged",
    "round_trip": "round_trip_flagged",
    "backdated_entry": "backdated_entry_flagged",
    "gst_mismatch": "gst_mismatch_flagged",
    "month_end_spike": "month_end_spike_flagged",
}


def _require_results_columns(results_df: pd.DataFrame, group_column: str) -> None:
    required = {group_column, "amount", "composite_score", "risk_tier"}
    missing = sorted(required.difference(results_df.columns))
    if missing:
        raise ValueError(f"Analysis results are missing required columns: {', '.join(missing)}")


def _risk_rows(results_df: pd.DataFrame, group_column: str, label: str) -> list[dict[str, Any]]:
    """Aggregate evidence without inferring fraud or a financial misstatement."""
    _require_results_columns(results_df, group_column)
    frame = results_df.copy()
    frame[group_column] = frame[group_column].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce").fillna(0.0)
    frame["composite_score"] = pd.to_numeric(frame["composite_score"], errors="coerce").fillna(0.0)
    frame["is_flagged"] = frame["risk_tier"].isin(["HIGH", "MEDIUM"])

    rows: list[dict[str, Any]] = []
    for name, group in frame.groupby(group_column, sort=False, dropna=False):
        flagged = group[group["is_flagged"]]
        detector_counts = {
            detector: int(group[column].fillna(False).astype(bool).sum())
            for detector, column in DETECTOR_COLUMNS.items()
            if column in group.columns
        }
        rows.append({
            label: str(name),
            "transaction_count": int(len(group)),
            "total_amount": round(float(group["amount"].abs().sum()), 2),
            "flagged_transaction_count": int(len(flagged)),
            "flagged_amount": round(float(flagged["amount"].abs().sum()), 2),
            "high_risk_count": int((group["risk_tier"] == "HIGH").sum()),
            "medium_risk_count": int((group["risk_tier"] == "MEDIUM").sum()),
            "average_risk_score": round(float(group["composite_score"].mean()), 4),
            "maximum_risk_score": round(float(group["composite_score"].max()), 4),
            "detector_counts": detector_counts,
        })

    return sorted(
        rows,
        key=lambda item: (-item["flagged_amount"], -item["maximum_risk_score"], item[label].lower()),
    )


def build_account_risk(results_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return account-level review prioritisation based on recorded detector evidence."""
    return _risk_rows(results_df, "account_head", "account_head")


def build_counterparty_risk(results_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return counterparty-level review prioritisation based on recorded detector evidence."""
    return _risk_rows(results_df, "counterparty_name", "counterparty_name")


def build_data_quality_coverage(dataframe: pd.DataFrame, metadata: dict[str, Any]) -> dict[str, Any]:
    """Report available audit context and ingestion outcomes without masking missing data."""
    report = metadata.get("ingestion_summary", {})
    missing_values = report.get("missing_values", {}) if isinstance(report, dict) else {}
    context_fields = ("counterparty_name", "reference_no", "posting_timestamp", "counterparty_gstin", "created_by")
    field_coverage = []
    total_rows = int(len(dataframe))
    for field in context_fields:
        present = field in dataframe.columns
        missing = int(missing_values.get(field, dataframe[field].isna().sum() if present else total_rows))
        field_coverage.append({
            "field": field,
            "available": present,
            "missing_rows": missing,
            "coverage_percent": round(100 * (total_rows - missing) / total_rows, 1) if total_rows else 0.0,
        })

    received = int(metadata.get("rows_received", report.get("total_rows", total_rows)))
    return {
        "source_filename": metadata.get("source_filename"),
        "source_format": metadata.get("source_format"),
        "rows_received": received,
        "rows_analyzed": total_rows,
        "rows_excluded": max(0, received - total_rows),
        "date_range": report.get("date_range", {}),
        "duplicate_transaction_ids": report.get("duplicate_transaction_ids", {}),
        "invalid_records": report.get("invalid_records", {}),
        "field_coverage": field_coverage,
        "note": "Coverage describes the uploaded dataset; unavailable fields limit the related review signals.",
    }

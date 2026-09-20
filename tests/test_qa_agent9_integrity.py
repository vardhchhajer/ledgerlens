"""
QA Agent 9: Full Integration & Data Integrity Forensics Test Suite
==================================================================
Scope: End-to-end data tracing from raw upload to transaction drilldown.

Verifications:
1. Construct realistic financial ledger dataset (50 transactions across
   multiple accounts, counterparties, amounts, and dates).
2. Trace every transaction through each pipeline stage:
   - Stage 1: Raw Ingestion
   - Stage 2: Canonical Mapping & Standardization
   - Stage 3: Missing Value & Duplicate Cleaning
   - Stage 4: Feature Engineering
   - Stage 5: Model Training & Scoring
   - Stage 6: Detection & Risk Aggregation
   - Stage 7: Session Storage & Retrieval
   - Stage 8: API Results & Drilldown
3. Verification Invariants:
   - ZERO unexplained row drops or row duplications.
   - Canonical field preservation: transaction_id, entry_date, amount,
     debit_credit, account_head, counterparty_name must match original values.
   - Exact row count tracking at each pipeline stage.
"""

import io
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.detectors.benford import BenfordDetector
from backend.app.detectors.duplicates import DuplicateDetector
from backend.app.detectors.isolation_forest import (
    score_transactions,
    train_isolation_forest,
)
from backend.app.ingestion.loaders import (
    generate_ingestion_report,
    handle_missing_values,
    load_csv,
    load_excel,
    map_columns_to_schema,
    normalize_account_names,
    remove_exact_duplicates,
    standardize_amounts,
    standardize_dates,
    validate_schema,
)
from backend.app.main import create_app
from backend.app.processing.analysis_orchestrator import run_analysis
from backend.app.processing.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    engineer_features,
)
from backend.app.scoring.risk_engine import RiskEngine
from backend.app.storage.session_store import (
    create_session,
    load_dataframe,
    load_results,
    reset_session_store,
    save_dataframe,
)


@pytest.fixture(autouse=True)
def clean_storage_fixture():
    """Reset the session repository before and after each test execution."""
    reset_session_store()
    yield
    reset_session_store()


# ============================================================================
# BENCHMARK 50-TRANSACTION REALISTIC FINANCIAL LEDGER
# ============================================================================

def build_benchmark_50_transactions() -> List[Dict[str, Any]]:
    """
    Construct a realistic 50-transaction financial ledger dataset.

    Characteristics:
    - 50 unique transaction IDs (TX_001 .. TX_050).
    - 10 distinct account heads (Office Supplies, Legal Fees, IT Expenses, etc.).
    - 9 distinct counterparties (Apex Advisory, TechServe, Rapid Transport, etc.).
    - Realistic amounts ranging from ₹350.00 to ₹850,000.00.
    - Dates spanning 4 calendar months (Jan–Apr 2025).
    - Both debits (47) and credits (3).
    - Diverse transaction profiles including standard operational costs,
      month-end accruals, capital expenditures, near-duplicates, and outliers.
    """
    return [
        # Office Supplies (STANDARD STATIONERY DEPOT) - 5 tx
        {"transaction_id": "TX_001", "entry_date": "2025-01-05", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 1250.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_002", "entry_date": "2025-01-18", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 840.50, "debit_credit": "Dr"},
        {"transaction_id": "TX_003", "entry_date": "2025-02-03", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 2100.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_004", "entry_date": "2025-02-20", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 450.75, "debit_credit": "Dr"},
        {"transaction_id": "TX_005", "entry_date": "2025-03-12", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 1675.25, "debit_credit": "Dr"},

        # Legal & Professional Fees (APEX ADVISORY SERVICES) - 5 tx
        {"transaction_id": "TX_006", "entry_date": "2025-01-10", "account_head": "LEGAL & PROFESSIONAL FEES", "counterparty_name": "APEX ADVISORY SERVICES", "amount": 45000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_007", "entry_date": "2025-01-25", "account_head": "LEGAL & PROFESSIONAL FEES", "counterparty_name": "APEX ADVISORY SERVICES", "amount": 52000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_008", "entry_date": "2025-02-14", "account_head": "LEGAL & PROFESSIONAL FEES", "counterparty_name": "APEX ADVISORY SERVICES", "amount": 48500.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_009", "entry_date": "2025-03-05", "account_head": "LEGAL & PROFESSIONAL FEES", "counterparty_name": "APEX ADVISORY SERVICES", "amount": 51000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_010", "entry_date": "2025-03-28", "account_head": "LEGAL & PROFESSIONAL FEES", "counterparty_name": "APEX ADVISORY SERVICES", "amount": 47500.00, "debit_credit": "Dr"},

        # IT & Software Expenses (TECHSERVE SYSTEMS LTD) - 5 tx
        {"transaction_id": "TX_011", "entry_date": "2025-01-08", "account_head": "IT & SOFTWARE EXPENSES", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 15600.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_012", "entry_date": "2025-01-22", "account_head": "IT & SOFTWARE EXPENSES", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 23400.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_013", "entry_date": "2025-02-11", "account_head": "IT & SOFTWARE EXPENSES", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 18200.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_014", "entry_date": "2025-03-01", "account_head": "IT & SOFTWARE EXPENSES", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 31000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_015", "entry_date": "2025-03-19", "account_head": "IT & SOFTWARE EXPENSES", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 14800.00, "debit_credit": "Dr"},

        # Rent & Facilities (CITY COMMERCIAL PROPERTIES) - 4 tx
        {"transaction_id": "TX_016", "entry_date": "2025-01-01", "account_head": "RENT & FACILITIES", "counterparty_name": "CITY COMMERCIAL PROPERTIES", "amount": 125000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_017", "entry_date": "2025-02-01", "account_head": "RENT & FACILITIES", "counterparty_name": "CITY COMMERCIAL PROPERTIES", "amount": 125000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_018", "entry_date": "2025-03-01", "account_head": "RENT & FACILITIES", "counterparty_name": "CITY COMMERCIAL PROPERTIES", "amount": 125000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_019", "entry_date": "2025-04-01", "account_head": "RENT & FACILITIES", "counterparty_name": "CITY COMMERCIAL PROPERTIES", "amount": 125000.00, "debit_credit": "Dr"},

        # Utilities (METRO POWER & WATER CORP) - 4 tx
        {"transaction_id": "TX_020", "entry_date": "2025-01-15", "account_head": "UTILITIES", "counterparty_name": "METRO POWER & WATER CORP", "amount": 14200.50, "debit_credit": "Dr"},
        {"transaction_id": "TX_021", "entry_date": "2025-02-15", "account_head": "UTILITIES", "counterparty_name": "METRO POWER & WATER CORP", "amount": 16350.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_022", "entry_date": "2025-03-15", "account_head": "UTILITIES", "counterparty_name": "METRO POWER & WATER CORP", "amount": 13900.25, "debit_credit": "Dr"},
        {"transaction_id": "TX_023", "entry_date": "2025-04-15", "account_head": "UTILITIES", "counterparty_name": "METRO POWER & WATER CORP", "amount": 15120.00, "debit_credit": "Dr"},

        # Travel & Conveyance (GLOBAL LOGISTICS CORP) - 5 tx
        {"transaction_id": "TX_024", "entry_date": "2025-01-12", "account_head": "TRAVEL & CONVEYANCE", "counterparty_name": "GLOBAL LOGISTICS CORP", "amount": 3200.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_025", "entry_date": "2025-01-29", "account_head": "TRAVEL & CONVEYANCE", "counterparty_name": "GLOBAL LOGISTICS CORP", "amount": 5400.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_026", "entry_date": "2025-02-18", "account_head": "TRAVEL & CONVEYANCE", "counterparty_name": "GLOBAL LOGISTICS CORP", "amount": 2850.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_027", "entry_date": "2025-03-08", "account_head": "TRAVEL & CONVEYANCE", "counterparty_name": "GLOBAL LOGISTICS CORP", "amount": 6100.50, "debit_credit": "Dr"},
        {"transaction_id": "TX_028", "entry_date": "2025-03-24", "account_head": "TRAVEL & CONVEYANCE", "counterparty_name": "GLOBAL LOGISTICS CORP", "amount": 4200.00, "debit_credit": "Dr"},

        # Marketing & Advertising (VERTEX MARKETING AGENCY) - 5 tx
        {"transaction_id": "TX_029", "entry_date": "2025-01-16", "account_head": "MARKETING & ADVERTISING", "counterparty_name": "VERTEX MARKETING AGENCY", "amount": 35000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_030", "entry_date": "2025-02-05", "account_head": "MARKETING & ADVERTISING", "counterparty_name": "VERTEX MARKETING AGENCY", "amount": 42500.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_031", "entry_date": "2025-02-25", "account_head": "MARKETING & ADVERTISING", "counterparty_name": "VERTEX MARKETING AGENCY", "amount": 38000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_032", "entry_date": "2025-03-14", "account_head": "MARKETING & ADVERTISING", "counterparty_name": "VERTEX MARKETING AGENCY", "amount": 41000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_033", "entry_date": "2025-04-02", "account_head": "MARKETING & ADVERTISING", "counterparty_name": "VERTEX MARKETING AGENCY", "amount": 39500.00, "debit_credit": "Dr"},

        # Consulting Charges (PINNACLE CONSULTING GROUP) - 5 tx
        {"transaction_id": "TX_034", "entry_date": "2025-01-20", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 60000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_035", "entry_date": "2025-02-10", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 65000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_036", "entry_date": "2025-03-02", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 58000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_037", "entry_date": "2025-03-22", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 62000.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_038", "entry_date": "2025-04-10", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 64000.00, "debit_credit": "Dr"},

        # Freight & Delivery (RAPID TRANSPORT PVT LTD) - 5 tx
        {"transaction_id": "TX_039", "entry_date": "2025-01-14", "account_head": "FREIGHT & DELIVERY", "counterparty_name": "RAPID TRANSPORT PVT LTD", "amount": 8900.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_040", "entry_date": "2025-01-30", "account_head": "FREIGHT & DELIVERY", "counterparty_name": "RAPID TRANSPORT PVT LTD", "amount": 11200.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_041", "entry_date": "2025-02-16", "account_head": "FREIGHT & DELIVERY", "counterparty_name": "RAPID TRANSPORT PVT LTD", "amount": 9500.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_042", "entry_date": "2025-03-06", "account_head": "FREIGHT & DELIVERY", "counterparty_name": "RAPID TRANSPORT PVT LTD", "amount": 10400.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_043", "entry_date": "2025-03-26", "account_head": "FREIGHT & DELIVERY", "counterparty_name": "RAPID TRANSPORT PVT LTD", "amount": 9800.00, "debit_credit": "Dr"},

        # Credit adjustments / vendor rebates - 3 tx
        {"transaction_id": "TX_044", "entry_date": "2025-01-31", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 350.00, "debit_credit": "Cr"},
        {"transaction_id": "TX_045", "entry_date": "2025-02-28", "account_head": "TRAVEL & CONVEYANCE", "counterparty_name": "GLOBAL LOGISTICS CORP", "amount": 750.00, "debit_credit": "Cr"},
        {"transaction_id": "TX_046", "entry_date": "2025-03-31", "account_head": "IT & SOFTWARE EXPENSES", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 1200.00, "debit_credit": "Cr"},

        # Statistical outlier / high amount anomaly - 1 tx
        {"transaction_id": "TX_047", "entry_date": "2025-03-25", "account_head": "OFFICE SUPPLIES", "counterparty_name": "STANDARD STATIONERY DEPOT", "amount": 850000.00, "debit_credit": "Dr"},

        # Suspicious near-duplicate pair (audit pattern: same amount/party, adjacent dates) - 2 tx
        {"transaction_id": "TX_048", "entry_date": "2025-04-12", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 73500.00, "debit_credit": "Dr"},
        {"transaction_id": "TX_049", "entry_date": "2025-04-13", "account_head": "CONSULTING CHARGES", "counterparty_name": "PINNACLE CONSULTING GROUP", "amount": 73500.00, "debit_credit": "Dr"},

        # Capital equipment asset purchase - 1 tx
        {"transaction_id": "TX_050", "entry_date": "2025-04-20", "account_head": "EQUIPMENT & ASSETS", "counterparty_name": "TECHSERVE SYSTEMS LTD", "amount": 450000.00, "debit_credit": "Dr"},
    ]


def build_benchmark_csv_bytes() -> bytes:
    """Serialize the benchmark dataset to CSV bytes."""
    df = pd.DataFrame(build_benchmark_50_transactions())
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


# ============================================================================
# TEST SUITE 1: END-TO-END PIPELINE STAGE-BY-STAGE ROW COUNT & IDENTITY TRACE
# ============================================================================

class TestEndToEndPipelineTrace:
    """
    Traces every single transaction across all 8 pipeline stages:
    1. Raw Ingestion
    2. Canonical Mapping & Standardization
    3. Missing Value & Duplicate Cleaning
    4. Feature Engineering
    5. Model Training & Scoring
    6. Detection & Risk Aggregation
    7. Session Storage & Retrieval
    8. API Results & Drilldown
    """

    def test_complete_pipeline_trace_with_exact_row_counts(self):
        """
        Execute full end-to-end tracing on 50 transactions.
        Verifies exact row count = 50 at every stage and zero unexplained drops.
        """
        raw_records = build_benchmark_50_transactions()
        total_input_rows = len(raw_records)
        assert total_input_rows == 50, "Benchmark must have exactly 50 transactions"
        expected_tx_ids = [r["transaction_id"] for r in raw_records]

        # Stage row count tracking ledger
        stage_counts: Dict[str, int] = {}

        # --------------------------------------------------------------------
        # Stage 1: Raw Ingestion
        # --------------------------------------------------------------------
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as tmp:
            tmp_path = tmp.name
            df_in = pd.DataFrame(raw_records)
            df_in.to_csv(tmp_path, index=False)

        try:
            raw_df = load_csv(tmp_path)
            stage_counts["1_raw_ingestion"] = len(raw_df)
            assert len(raw_df) == 50, f"Stage 1 expected 50, got {len(raw_df)}"
            assert list(raw_df["transaction_id"]) == expected_tx_ids
            assert raw_df["transaction_id"].duplicated().sum() == 0

            # ----------------------------------------------------------------
            # Stage 2: Canonical Mapping & Standardization
            # ----------------------------------------------------------------
            mapped_df = map_columns_to_schema(raw_df, "csv")
            dated_df = standardize_dates(mapped_df)
            amount_df = standardize_amounts(dated_df)
            norm_df = normalize_account_names(amount_df)

            is_valid, errors = validate_schema(norm_df)
            assert is_valid is True, f"Schema validation failed: {errors}"

            ingestion_report = generate_ingestion_report(norm_df)
            assert ingestion_report["total_rows"] == 50
            assert ingestion_report["invalid_records"]["count"] == 0
            assert ingestion_report["duplicate_transaction_ids"]["count"] == 0

            stage_counts["2_canonical_standardization"] = len(norm_df)
            assert len(norm_df) == 50, f"Stage 2 expected 50, got {len(norm_df)}"
            assert list(norm_df["transaction_id"]) == expected_tx_ids

            # ----------------------------------------------------------------
            # Stage 3: Missing Value & Duplicate Cleaning
            # ----------------------------------------------------------------
            cleaned_df = handle_missing_values(norm_df)
            stage_counts["3a_missing_value_cleaning"] = len(cleaned_df)
            assert len(cleaned_df) == 50, "Missing value handler unexpectedly dropped rows"

            dedup_df = remove_exact_duplicates(cleaned_df)
            stage_counts["3b_duplicate_cleaning"] = len(dedup_df)
            assert len(dedup_df) == 50, "Exact deduplicator unexpectedly dropped unique rows"
            assert list(dedup_df["transaction_id"]) == expected_tx_ids

            # ----------------------------------------------------------------
            # Stage 4: Feature Engineering
            # ----------------------------------------------------------------
            features_df = engineer_features(dedup_df)
            stage_counts["4_feature_engineering"] = len(features_df)
            assert len(features_df) == 50, f"Stage 4 expected 50, got {len(features_df)}"
            assert list(features_df["transaction_id"]) == expected_tx_ids
            assert len(features_df.columns) == len(ALL_FEATURE_COLUMNS)

            # Strict numerical integrity: 100% finite features
            for col in MODEL_FEATURE_COLUMNS:
                assert np.isfinite(features_df[col]).all(), f"Feature column '{col}' contains non-finite values"

            # ----------------------------------------------------------------
            # Stage 5: Model Training & Scoring
            # ----------------------------------------------------------------
            if_model = train_isolation_forest(features_df, contamination=0.05, random_state=42)
            if_scores_df = score_transactions(if_model, features_df)
            stage_counts["5_model_scoring"] = len(if_scores_df)
            assert len(if_scores_df) == 50, f"Stage 5 expected 50, got {len(if_scores_df)}"
            assert list(if_scores_df["transaction_id"]) == expected_tx_ids
            assert if_scores_df["score"].between(0.0, 1.0).all()

            # ----------------------------------------------------------------
            # Stage 6: Detection & Risk Aggregation
            # ----------------------------------------------------------------
            dup_detector = DuplicateDetector()
            dup_results = dup_detector.detect(dedup_df)
            assert len(dup_results) == 50, f"Duplicate detector returned {len(dup_results)} results, expected 50"

            benford_detector = BenfordDetector()
            benford_results = benford_detector.detect(dedup_df)
            assert len(benford_results) == 50, f"Benford detector returned {len(benford_results)} results, expected 50"

            # Index detections and evaluate composite risk
            all_dets_by_tx: Dict[str, List[Any]] = {tid: [] for tid in expected_tx_ids}
            for _, row in if_scores_df.iterrows():
                from backend.app.models.schemas import DetectionResult
                all_dets_by_tx[str(row["transaction_id"])].append(
                    DetectionResult(
                        transaction_id=str(row["transaction_id"]),
                        detector_name="isolation_forest",
                        is_flagged=bool(row["is_flagged"]),
                        score=float(row["score"]),
                        reason=str(row["reason"]),
                    )
                )
            for det in dup_results:
                all_dets_by_tx[det.transaction_id].append(det)
            for det in benford_results:
                all_dets_by_tx[det.transaction_id].append(det)

            risk_engine = RiskEngine()
            risk_scores = {
                tid: risk_engine.evaluate_transaction(tid, dets)
                for tid, dets in all_dets_by_tx.items()
            }
            stage_counts["6_risk_aggregation"] = len(risk_scores)
            assert len(risk_scores) == 50, f"Stage 6 evaluated {len(risk_scores)} risk scores, expected 50"
            assert set(risk_scores.keys()) == set(expected_tx_ids)

            # ----------------------------------------------------------------
            # Stage 7: Session Storage & Retrieval
            # ----------------------------------------------------------------
            session_id = create_session({"source": "forensic_trace"})
            save_dataframe(session_id, dedup_df)
            retrieved_df = load_dataframe(session_id)
            assert len(retrieved_df) == 50
            assert list(retrieved_df["transaction_id"]) == expected_tx_ids

            analysis_result = run_analysis(session_id)
            stage_counts["7_session_storage"] = analysis_result.total_transactions
            assert analysis_result.total_transactions == 50
            assert len(analysis_result.results) == 50

            persisted_results_df = load_results(session_id)
            assert len(persisted_results_df) == 50
            assert list(persisted_results_df["transaction_id"]) == expected_tx_ids

            # ----------------------------------------------------------------
            # Stage 8: API Results & Drilldown
            # ----------------------------------------------------------------
            app = create_app()
            with TestClient(app) as client:
                # 8a. Results endpoint with full limit
                res_api = client.get(f"/api/results/{session_id}?limit=100")
                assert res_api.status_code == 200
                res_data = res_api.json()
                assert res_data["total_matching"] == 50
                assert len(res_data["results"]) == 50
                api_tx_ids = [r["transaction_id"] for r in res_data["results"]]
                assert api_tx_ids == expected_tx_ids

                # 8b. Summary stats endpoint
                summary_api = client.get(f"/api/summary/{session_id}")
                assert summary_api.status_code == 200
                sum_data = summary_api.json()
                assert sum_data["total_transactions"] == 50
                assert (
                    sum_data["high_risk_count"]
                    + sum_data["medium_risk_count"]
                    + sum_data["low_risk_count"]
                    == 50
                )

                # 8c. Drilldown endpoint for all 50 transactions
                drilldown_success_count = 0
                for tid in expected_tx_ids:
                    drill_res = client.get(f"/api/transactions/{session_id}/{tid}")
                    assert drill_res.status_code == 200, f"Drilldown failed for {tid}"
                    detail = drill_res.json()
                    assert detail["transaction"]["transaction_id"] == tid
                    assert "detections" in detail
                    assert "risk" in detail
                    assert "ml_explanation" in detail
                    drilldown_success_count += 1

                stage_counts["8_api_drilldown"] = drilldown_success_count
                assert drilldown_success_count == 50

            # Final Row Count Audit Across All Stages
            assert all(count == 50 for count in stage_counts.values()), (
                f"Row drop detected! Stage counts: {stage_counts}"
            )

        finally:
            Path(tmp_path).unlink(missing_ok=True)


# ============================================================================
# TEST SUITE 2: CANONICAL FIELD PRESERVATION ACROSS ALL 50 TRANSACTIONS
# ============================================================================

class TestCanonicalFieldPreservation:
    """
    Per-transaction field-by-field verification across the full pipeline.

    Preservation Invariant:
    Every original transaction field must be strictly preserved:
    - transaction_id: Exact string match
    - entry_date: Calendar date (YYYY-MM-DD) match
    - amount: Exact monetary float magnitude (diff < 1e-4)
    - debit_credit: Directional indicator ('Dr' or 'Cr')
    - account_head: Normalized account name match
    - counterparty_name: Normalized counterparty name match
    """

    def test_all_50_transactions_preserve_canonical_fields_in_drilldown(self):
        """
        Verify each of the 50 transactions preserves every canonical field
        when fetched via the API drill-down endpoint.
        """
        raw_records = build_benchmark_50_transactions()
        raw_map = {r["transaction_id"]: r for r in raw_records}

        csv_bytes = build_benchmark_csv_bytes()
        app = create_app()

        with TestClient(app) as client:
            # 1. Ingest via API
            upload_res = client.post(
                "/api/upload",
                files={"file": ("ledger_audit.csv", io.BytesIO(csv_bytes), "text/csv")},
            )
            assert upload_res.status_code == 201
            session_id = upload_res.json()["session_id"]
            assert upload_res.json()["row_count"] == 50

            # 2. Run Analysis
            analysis_res = client.post(f"/api/analysis/{session_id}")
            assert analysis_res.status_code == 200
            assert analysis_res.json()["total_transactions"] == 50

            # 3. Drill-down verification for each of the 50 transactions
            for tid, original in raw_map.items():
                res = client.get(f"/api/transactions/{session_id}/{tid}")
                assert res.status_code == 200, f"Transaction {tid} not found via drilldown API"

                data = res.json()
                tx = data["transaction"]

                # 1. transaction_id preservation
                assert tx["transaction_id"] == original["transaction_id"], (
                    f"ID mismatch: expected {original['transaction_id']}, got {tx['transaction_id']}"
                )

                # 2. entry_date preservation (calendar date prefix)
                assert str(tx["entry_date"]).startswith(original["entry_date"]), (
                    f"Date mismatch for {tid}: expected {original['entry_date']}, got {tx['entry_date']}"
                )

                # 3. amount preservation
                assert abs(float(tx["amount"]) - float(original["amount"])) < 1e-4, (
                    f"Amount mismatch for {tid}: expected {original['amount']}, got {tx['amount']}"
                )

                # 4. debit_credit preservation
                assert tx["debit_credit"] == original["debit_credit"], (
                    f"Dr/Cr mismatch for {tid}: expected {original['debit_credit']}, got {tx['debit_credit']}"
                )

                # 5. account_head preservation
                assert tx["account_head"] == original["account_head"], (
                    f"Account head mismatch for {tid}: expected {original['account_head']}, got {tx['account_head']}"
                )

                # 6. counterparty_name preservation
                assert tx["counterparty_name"] == original["counterparty_name"], (
                    f"Counterparty mismatch for {tid}: expected {original['counterparty_name']}, got {tx['counterparty_name']}"
                )

                # 7. Audit metadata & risk verification
                assert "detections" in data and len(data["detections"]) >= 3
                assert "risk" in data
                risk = data["risk"]
                assert 0.0 <= risk["composite_score"] <= 1.0
                assert risk["risk_tier"] in ("LOW", "MEDIUM", "HIGH")
                assert "top_reason" in risk and len(risk["top_reason"]) > 0
                assert data["ml_explanation"] is not None


# ============================================================================
# TEST SUITE 3: EXPLAINABLE DROPS VS. ZERO UNEXPLAINED DROPS
# ============================================================================

class TestExplainableDropsVsZeroUnexplainedDrops:
    """
    Forensic test verifying that:
    - Clean valid transactions have ZERO drops.
    - Faulty rows (missing critical fields, exact duplicates) are dropped ONLY
      for documented audit reasons and at the exact designated pipeline stage.
    - No rows are dropped silently or inexplicably.
    """

    def test_explainable_row_drops_accounting(self):
        """
        Inject 5 known invalid records into the 50-row benchmark (total 55 rows):
        - 2 exact duplicate rows (should be dropped at Stage 3b)
        - 1 row missing amount (should be dropped at Stage 3a)
        - 1 row missing entry_date (should be dropped at Stage 3a)
        - 1 row missing transaction_id (should be dropped at Stage 3a)

        Verifies:
        - Stage 1: 55 rows
        - Stage 2: 55 rows
        - Stage 3a: 52 rows (exactly 3 missing-value drops)
        - Stage 3b: 50 rows (exactly 2 exact-duplicate drops)
        - Stages 4–8: strictly 50 rows (ZERO further drops)
        """
        records = build_benchmark_50_transactions()

        # Add 2 exact duplicate rows
        records.append(dict(records[0]))  # Duplicate of TX_001
        records.append(dict(records[5]))  # Duplicate of TX_006

        # Add 3 rows missing critical fields
        records.append({
            "transaction_id": "TX_MISSING_AMT",
            "entry_date": "2025-01-15",
            "account_head": "OFFICE SUPPLIES",
            "counterparty_name": "ACME CORP",
            "amount": np.nan,  # Missing amount
            "debit_credit": "Dr",
        })
        records.append({
            "transaction_id": "TX_MISSING_DATE",
            "entry_date": None,  # Missing date
            "account_head": "OFFICE SUPPLIES",
            "counterparty_name": "ACME CORP",
            "amount": 500.00,
            "debit_credit": "Dr",
        })
        records.append({
            "transaction_id": None,  # Missing transaction ID
            "entry_date": "2025-01-15",
            "account_head": "OFFICE SUPPLIES",
            "counterparty_name": "ACME CORP",
            "amount": 750.00,
            "debit_credit": "Dr",
        })

        assert len(records) == 55

        # Stage 1: Raw Ingestion
        raw_df = pd.DataFrame(records)
        assert len(raw_df) == 55

        # Stage 2: Canonical Mapping & Standardization
        mapped_df = map_columns_to_schema(raw_df, "csv")
        dated_df = standardize_dates(mapped_df)
        amount_df = standardize_amounts(dated_df)
        norm_df = normalize_account_names(amount_df)
        assert len(norm_df) == 55

        # Stage 3a: Missing Value Handler
        cleaned_df = handle_missing_values(norm_df)
        assert len(cleaned_df) == 52, f"Expected 52 rows after dropping 3 invalid, got {len(cleaned_df)}"
        # Verify exactly the 3 invalid rows were dropped
        remaining_ids = set(cleaned_df["transaction_id"].dropna())
        assert "TX_MISSING_AMT" not in remaining_ids
        assert "TX_MISSING_DATE" not in remaining_ids

        # Stage 3b: Deduplication Handler
        dedup_df = remove_exact_duplicates(cleaned_df)
        assert len(dedup_df) == 50, f"Expected 50 rows after dropping 2 exact duplicates, got {len(dedup_df)}"

        # Stage 4: Feature Engineering
        features_df = engineer_features(dedup_df)
        assert len(features_df) == 50

        # Stage 5–8: Analysis Orchestration & Storage
        session_id = create_session()
        save_dataframe(session_id, dedup_df)
        result = run_analysis(session_id)

        assert result.total_transactions == 50
        assert len(result.results) == 50

        results_df = load_results(session_id)
        assert len(results_df) == 50

        # Verify all original benchmark IDs are present
        benchmark_ids = {f"TX_{i:03d}" for i in range(1, 51)}
        persisted_ids = set(results_df["transaction_id"])
        assert persisted_ids == benchmark_ids, "Benchmark ID set mismatch!"


# ============================================================================
# TEST SUITE 4: MULTI-FORMAT INGESTION DATA INTEGRITY (EXCEL & CSV ALIASES)
# ============================================================================

class TestMultiFormatIngestionFidelity:
    """
    Verifies that file format differences (Excel .xlsx vs CSV) and diverse
    column header naming conventions do not cause row drops or data corruption.
    """

    def test_excel_workbook_ingestion_preserves_all_50_rows(self):
        """
        Verify end-to-end ingestion and analysis of an Excel (.xlsx) workbook.
        """
        records = build_benchmark_50_transactions()
        df = pd.DataFrame(records)

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name
            df.to_excel(tmp_path, index=False, sheet_name="Ledger")

        try:
            # 1. Ingest via load_excel
            raw_excel_df = load_excel(tmp_path)
            assert len(raw_excel_df) == 50

            # 2. Canonicalization
            mapped_df = map_columns_to_schema(raw_excel_df, "excel")
            dated_df = standardize_dates(mapped_df)
            amount_df = standardize_amounts(dated_df)
            norm_df = normalize_account_names(amount_df)
            cleaned_df = handle_missing_values(norm_df)
            dedup_df = remove_exact_duplicates(cleaned_df)
            assert len(dedup_df) == 50

            # 3. Session & Analysis
            session_id = create_session({"format": "excel"})
            save_dataframe(session_id, dedup_df)
            result = run_analysis(session_id)

            assert result.total_transactions == 50
            assert len(result.results) == 50

            # 4. Field verification for extreme records (first, middle, last)
            res_map = {r["transaction_id"]: r for r in result.results}
            for tid in ["TX_001", "TX_025", "TX_050"]:
                orig = next(r for r in records if r["transaction_id"] == tid)
                res = res_map[tid]
                assert res["transaction_id"] == orig["transaction_id"]
                assert abs(res["amount"] - orig["amount"]) < 1e-4
                assert res["account_head"] == orig["account_head"]
                assert res["counterparty_name"] == orig["counterparty_name"]
                assert res["debit_credit"] == orig["debit_credit"]

        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_source_column_alias_mapping_preservation(self):
        """
        Verify mapping of disparate column headers (e.g. 'Voucher_No', 'Posting_Date',
        'Particulars', 'Vendor_Name', 'Txn_Amount', 'Dr/Cr') retains all 50 rows.
        """
        records = build_benchmark_50_transactions()
        aliased_records = []
        for r in records:
            aliased_records.append({
                "Voucher_No": r["transaction_id"],
                "Posting_Date": r["entry_date"],
                "Particulars": r["account_head"],
                "Vendor_Name": r["counterparty_name"],
                "Txn_Amount": r["amount"],
                "Dr/Cr": r["debit_credit"],
            })

        raw_df = pd.DataFrame(aliased_records)
        assert len(raw_df) == 50

        mapped_df = map_columns_to_schema(raw_df, "csv")
        assert "transaction_id" in mapped_df.columns
        assert "entry_date" in mapped_df.columns
        assert "account_head" in mapped_df.columns
        assert "counterparty_name" in mapped_df.columns
        assert "amount" in mapped_df.columns
        assert "debit_credit" in mapped_df.columns
        assert len(mapped_df) == 50

        cleaned_df = handle_missing_values(normalize_account_names(standardize_amounts(standardize_dates(mapped_df))))
        assert len(cleaned_df) == 50
        assert list(cleaned_df["transaction_id"]) == [r["transaction_id"] for r in records]


# ============================================================================
# TEST SUITE 5: RISK AGGREGATION & SUMMARY MATHEMATICAL INTEGRITY
# ============================================================================

class TestSummaryMetricsConsistency:
    """
    Verifies mathematical and statistical invariants across summary reporting:
    - high_risk_count + medium_risk_count + low_risk_count == total_transactions == 50
    - flagged_transactions == high_risk_count + medium_risk_count
    - total_flagged_amount accurately reflects sum of flagged transaction amounts
    """

    def test_mathematical_consistency_guarantee(self):
        """
        Execute analysis on the benchmark 50 transactions and assert strict
        mathematical consistency of all risk tier aggregations.
        """
        records = build_benchmark_50_transactions()
        df = pd.DataFrame(records)
        df["entry_date"] = pd.to_datetime(df["entry_date"])

        session_id = create_session()
        save_dataframe(session_id, df)

        result = run_analysis(session_id)
        s = result.summary

        # 1. Transaction identity
        assert result.total_transactions == 50
        assert s["total_transactions"] == 50

        # 2. Risk tier sum invariant
        tier_sum = s["high_risk_count"] + s["medium_risk_count"] + s["low_risk_count"]
        assert tier_sum == 50, f"Tier sum {tier_sum} != 50"

        # 3. Flagged count invariant
        assert s["flagged_transactions"] == s["high_risk_count"] + s["medium_risk_count"]

        # 4. Detector counts sanity
        assert s["detector_counts"]["isolation_forest"] >= 0
        assert s["detector_counts"]["duplicate_detector"] >= 0
        assert s["detector_counts"]["benford_detector"] >= 0

        # 5. Flagged amount calculation
        results_df = load_results(session_id)
        flagged_rows = results_df[results_df["risk_tier"].isin(["HIGH", "MEDIUM"])]
        expected_flagged_amt = round(float(flagged_rows["amount"].sum()), 2)
        assert round(s["total_flagged_amount"], 2) == expected_flagged_amt

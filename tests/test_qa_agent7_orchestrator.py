"""
Comprehensive QA Test Suite for Function 26: Master Analysis Orchestrator (run_analysis)
========================================================================================
Agent 7: Analysis Pipeline Orchestrator QA

Target Function:
- Function 26: backend.app.processing.analysis_orchestrator.run_analysis

Verification Coverage:
1. Full pipeline trace:
   load_dataframe -> engineer_features -> train_isolation_forest -> score_transactions ->
   DuplicateDetector -> BenfordDetector -> RiskEngine -> explain_with_shap ->
   generate_ml_explanation -> save_results.
2. Transaction ID preservation:
   Input transaction_ids match output results_df exactly in count, order, and uniqueness.
3. Detector score aggregation:
   composite_score and risk_tier (HIGH, MEDIUM, LOW) correctly reflect contributing detectors
   and conform to RiskEngine threshold logic.
4. Summary statistics consistency:
   high_risk_count + medium_risk_count + low_risk_count == total_transactions.
   flagged_transactions == high_risk_count + medium_risk_count.
   detector_counts match row-level flags.
   total_flagged_amount matches sum of HIGH + MEDIUM amounts.
5. Explainability generation:
   Flagged transactions have non-empty, CA-readable, non-accusatory ml_explanation.
   explain_with_shap produces top_features for flagged transactions.
   Orchestrator results field inspection for shap_top_features.
6. Error handling and lifecycle resilience:
   Missing session raises KeyError.
   Empty session raises ValueError and sets status to 'failed'.
   Status lifecycle transitions: 'running' -> 'completed' / 'failed'.
7. Forensic defect tracking:
   DEF-02: Omission of reference_no, description, and shap_top_features from results_rows.
   DEF-04: Lack of enclosing try-except around ML pipeline stages.
"""

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

from backend.app.detectors.benford import BenfordDetector
from backend.app.detectors.duplicates import DuplicateDetector
import backend.app.detectors.isolation_forest as if_module
from backend.app.models.schemas import AnalysisResult
import backend.app.processing.analysis_orchestrator as orch_module
from backend.app.processing.analysis_orchestrator import run_analysis
import backend.app.processing.feature_engineering as fe_module
import backend.app.scoring.explainer as explainer_module
from backend.app.scoring.risk_engine import RiskEngine
import backend.app.storage.session_store as store_module
from backend.app.storage.session_store import (
    create_session,
    get_session_status,
    load_dataframe,
    load_results,
    reset_session_store,
    save_dataframe,
    set_session_status,
)


@pytest.fixture(autouse=True)
def clean_store():
    """Ensure session store is completely clean before and after every test."""
    reset_session_store()
    yield
    reset_session_store()


def _build_test_dataset(n_normal: int = 15) -> pd.DataFrame:
    """
    Construct a canonical audit transaction dataset with:
    - n_normal standard business transactions
    - 1 extreme amount anomaly spike (outlier)
    - 2 near-duplicate transactions (duplicate cluster)
    Total rows = n_normal + 3.
    """
    rows: List[Dict[str, Any]] = []

    # Normal transactions
    for i in range(n_normal):
        rows.append({
            "transaction_id": f"TX_{i:03d}",
            "entry_date": f"2025-04-{(i % 20) + 1:02d}",
            "account_head": "Stationery & Office Supplies",
            "counterparty_name": "Standard Supplies Ltd",
            "amount": round(500.0 + (i * 25.0), 2),
            "debit_credit": "Dr",
            "reference_no": f"REF-{i:04d}",
            "description": f"Office supplies purchase batch {i}",
        })

    # Extreme amount anomaly spike
    rows.append({
        "transaction_id": "TX_ANOMALY_SPIKE",
        "entry_date": "2025-04-15",
        "account_head": "Stationery & Office Supplies",
        "counterparty_name": "Standard Supplies Ltd",
        "amount": 750000.0,
        "debit_credit": "Dr",
        "reference_no": "REF-SPIKE-999",
        "description": "Urgent executive supply purchase",
    })

    # Duplicate pair
    rows.append({
        "transaction_id": "TX_DUP_001",
        "entry_date": "2025-04-20",
        "account_head": "Professional Advisory Fees",
        "counterparty_name": "Apex Advisory Partners",
        "amount": 45000.0,
        "debit_credit": "Dr",
        "reference_no": "REF-DUP-001",
        "description": "Advisory retainer fee payment 1",
    })
    rows.append({
        "transaction_id": "TX_DUP_002",
        "entry_date": "2025-04-21",
        "account_head": "Professional Advisory Fees",
        "counterparty_name": "Apex Advisory Partners",
        "amount": 45000.0,
        "debit_credit": "Dr",
        "reference_no": "REF-DUP-002",
        "description": "Advisory retainer fee payment 2",
    })

    return pd.DataFrame(rows)


@pytest.fixture
def executed_session():
    """Fixture providing a completed analysis session with standard test data."""
    df = _build_test_dataset(n_normal=15)
    session_id = create_session({"source_file": "audit_ledger_q1.csv"})
    save_dataframe(session_id, df)
    result = run_analysis(session_id)
    return session_id, df, result


# ============================================================================
# 1. FULL PIPELINE TRACE VERIFICATION
# ============================================================================

class TestPipelineTrace:
    """Verifies end-to-end trace across all 10 canonical pipeline components."""

    def test_full_pipeline_component_trace(self):
        """
        Trace the exact execution call sequence of all 10 pipeline components:
        1. load_dataframe
        2. engineer_features
        3. train_isolation_forest
        4. score_transactions
        5. DuplicateDetector.detect
        6. BenfordDetector.detect
        7. RiskEngine.evaluate_transaction (or aggregate_transaction_scores)
        8. explain_with_shap
        9. generate_ml_explanation
        10. save_results
        """
        df = _build_test_dataset(n_normal=15)
        session_id = create_session({"source": "trace_test.csv"})
        save_dataframe(session_id, df)

        execution_order: List[str] = []

        # Wrap load_dataframe
        orig_load_df = store_module.load_dataframe
        def trace_load_dataframe(*args, **kwargs):
            execution_order.append("load_dataframe")
            return orig_load_df(*args, **kwargs)

        # Wrap engineer_features
        orig_eng = fe_module.engineer_features
        def trace_engineer_features(*args, **kwargs):
            execution_order.append("engineer_features")
            return orig_eng(*args, **kwargs)

        # Wrap train_isolation_forest
        orig_train_if = if_module.train_isolation_forest
        def trace_train_isolation_forest(*args, **kwargs):
            execution_order.append("train_isolation_forest")
            return orig_train_if(*args, **kwargs)

        # Wrap score_transactions
        orig_score_if = if_module.score_transactions
        def trace_score_transactions(*args, **kwargs):
            execution_order.append("score_transactions")
            return orig_score_if(*args, **kwargs)

        # Wrap DuplicateDetector.detect
        orig_dup_detect = DuplicateDetector.detect
        def trace_duplicate_detect(self, *args, **kwargs):
            execution_order.append("DuplicateDetector.detect")
            return orig_dup_detect(self, *args, **kwargs)

        # Wrap BenfordDetector.detect
        orig_ben_detect = BenfordDetector.detect
        def trace_benford_detect(self, *args, **kwargs):
            execution_order.append("BenfordDetector.detect")
            return orig_ben_detect(self, *args, **kwargs)

        # Wrap RiskEngine.evaluate_transaction
        orig_risk_eval = RiskEngine.evaluate_transaction
        def trace_risk_evaluate(*args, **kwargs):
            if "RiskEngine.evaluate" not in execution_order:
                execution_order.append("RiskEngine.evaluate")
            return orig_risk_eval(*args, **kwargs)

        # Wrap explain_with_shap
        orig_explain_shap = explainer_module.explain_with_shap
        def trace_explain_with_shap(*args, **kwargs):
            if "explain_with_shap" not in execution_order:
                execution_order.append("explain_with_shap")
            return orig_explain_shap(*args, **kwargs)

        # Wrap generate_ml_explanation
        orig_gen_ml = explainer_module.generate_ml_explanation
        def trace_generate_ml(*args, **kwargs):
            if "generate_ml_explanation" not in execution_order:
                execution_order.append("generate_ml_explanation")
            return orig_gen_ml(*args, **kwargs)

        # Wrap save_results
        orig_save_res = store_module.save_results
        def trace_save_results(*args, **kwargs):
            execution_order.append("save_results")
            return orig_save_res(*args, **kwargs)

        with patch.object(orch_module, "load_dataframe", side_effect=trace_load_dataframe), \
             patch.object(orch_module, "engineer_features", side_effect=trace_engineer_features), \
             patch.object(orch_module, "train_isolation_forest", side_effect=trace_train_isolation_forest), \
             patch.object(orch_module, "score_transactions", side_effect=trace_score_transactions), \
             patch.object(DuplicateDetector, "detect", trace_duplicate_detect), \
             patch.object(BenfordDetector, "detect", trace_benford_detect), \
             patch.object(RiskEngine, "evaluate_transaction", side_effect=trace_risk_evaluate), \
             patch.object(orch_module, "explain_with_shap", side_effect=trace_explain_with_shap), \
             patch.object(orch_module, "generate_ml_explanation", side_effect=trace_generate_ml), \
             patch.object(orch_module, "save_results", side_effect=trace_save_results):

            result = run_analysis(session_id)

        # Verify all 10 stages were triggered
        expected_stages = [
            "load_dataframe",
            "engineer_features",
            "train_isolation_forest",
            "score_transactions",
            "DuplicateDetector.detect",
            "BenfordDetector.detect",
            "RiskEngine.evaluate",
            "explain_with_shap",
            "generate_ml_explanation",
            "save_results",
        ]
        for stage in expected_stages:
            assert stage in execution_order, f"Pipeline stage '{stage}' was not called during run_analysis!"

        # Verify sequential ordering: each stage appears before subsequent stages
        for i in range(len(expected_stages) - 1):
            s1 = expected_stages[i]
            s2 = expected_stages[i + 1]
            idx1 = execution_order.index(s1)
            idx2 = execution_order.index(s2)
            assert idx1 < idx2, f"Pipeline ordering broken: '{s1}' (pos {idx1}) appeared after '{s2}' (pos {idx2})!"

        assert isinstance(result, AnalysisResult)
        assert result.session_id == session_id

    def test_pipeline_trace_data_flow_integrity(self, executed_session):
        """Verify data flowing through pipeline retains correct cardinality and schema."""
        session_id, input_df, result = executed_session

        # 1. Output result structure
        assert isinstance(result, AnalysisResult)
        assert result.total_transactions == len(input_df)
        assert len(result.results) == len(input_df)

        # 2. Persisted results DataFrame structure
        stored_df = load_results(session_id)
        assert len(stored_df) == len(input_df)
        expected_columns = [
            "transaction_id", "entry_date", "account_head", "counterparty_name",
            "amount", "debit_credit", "is_flagged", "isolation_forest_score",
            "duplicate_score", "benford_score", "composite_score", "risk_tier",
            "contributing_detectors", "top_reason", "ml_explanation",
        ]
        for col in expected_columns:
            assert col in stored_df.columns, f"Required column '{col}' missing from saved results DataFrame!"


# ============================================================================
# 2. TRANSACTION ID PRESERVATION
# ============================================================================

class TestTransactionIdPreservation:
    """Verifies that input transaction IDs match output results exactly in count and order."""

    def test_transaction_id_preservation_count_and_order(self, executed_session):
        """Input transaction_ids must match output results_df exactly in count, values, and order."""
        session_id, input_df, result = executed_session

        input_ids = list(input_df["transaction_id"].astype(str))
        result_ids = [str(r["transaction_id"]) for r in result.results]

        # Check count
        assert len(result_ids) == len(input_ids), "Transaction count mismatch between input and output!"

        # Check exact sequence and order
        assert result_ids == input_ids, "Transaction ID sequence order altered by orchestrator!"

        # Check stored results DataFrame
        stored_df = load_results(session_id)
        stored_ids = list(stored_df["transaction_id"].astype(str))
        assert stored_ids == input_ids, "Transaction ID order in saved DataFrame does not match input!"

    def test_transaction_id_preservation_custom_alphanumeric_and_uuids(self):
        """Preserves custom alphanumeric formats, voucher numbers, and non-sequential IDs."""
        custom_ids = [
            "VCH/2025-04/001",
            "99999",
            "TX_OMEGA_ALPHA",
            "urn:uuid:f47ac10b-58cc-4372-a567-0e02b2c3d479",
            "00042",
            "BATCH#99.REV_2",
        ]
        # Add 12 normal rows to meet sample threshold
        for i in range(12):
            custom_ids.append(f"PAD_TX_{i:03d}")

        rows = []
        for i, cid in enumerate(custom_ids):
            rows.append({
                "transaction_id": cid,
                "entry_date": "2025-05-01",
                "account_head": "Legal & Audit Fees",
                "counterparty_name": "Senior Advocate Chamber",
                "amount": float(1000 + i * 50),
                "debit_credit": "Dr",
                "reference_no": f"REF-{i}",
                "description": f"Legal retainer entry {cid}",
            })
        df = pd.DataFrame(rows)

        session_id = create_session()
        save_dataframe(session_id, df)

        result = run_analysis(session_id)
        output_ids = [str(r["transaction_id"]) for r in result.results]
        assert output_ids == custom_ids, "Custom non-standard transaction IDs were modified or re-ordered!"

    def test_transaction_id_preservation_no_duplicates_dropped(self, executed_session):
        """Zero transactions may be dropped, duplicated, or synthesized during orchestration."""
        _, input_df, result = executed_session
        assert len(result.results) == len(input_df)
        assert len(set(r["transaction_id"] for r in result.results)) == len(input_df)


# ============================================================================
# 3. DETECTOR SCORE AGGREGATION & RISK ENGINE
# ============================================================================

class TestDetectorScoreAggregation:
    """Verifies multi-detector score synthesis, composite calibration, and risk tiers."""

    def test_composite_score_and_risk_tier_high_risk_anomaly(self, executed_session):
        """Outlier spike must be scored HIGH or elevated MEDIUM with correct contributing detectors."""
        _, _, result = executed_session

        spike_row = next(r for r in result.results if r["transaction_id"] == "TX_ANOMALY_SPIKE")

        # Composite score must be elevated
        assert spike_row["composite_score"] >= 0.40, f"Expected elevated composite score, got {spike_row['composite_score']}"
        assert spike_row["risk_tier"] in ("HIGH", "MEDIUM")
        assert spike_row["is_flagged"] is True

        # Isolation Forest score must be elevated
        assert spike_row["isolation_forest_score"] >= 0.50
        assert spike_row["isolation_forest_flagged"] is True
        assert "isolation_forest" in spike_row["contributing_detectors"]
        assert len(spike_row["top_reason"]) > 5

    def test_duplicate_detector_score_and_flag_propagation(self, executed_session):
        """Duplicate transactions must have duplicate detector flags and scores propagated."""
        _, _, result = executed_session

        dup1 = next(r for r in result.results if r["transaction_id"] == "TX_DUP_001")
        dup2 = next(r for r in result.results if r["transaction_id"] == "TX_DUP_002")

        # Duplicate detector flags must be True
        assert dup1["duplicate_flagged"] is True
        assert dup2["duplicate_flagged"] is True
        assert dup1["dup_flagged"] is True
        assert dup2["dup_flagged"] is True

        # Duplicate scores must be elevated
        assert dup1["duplicate_score"] >= 0.70
        assert dup2["duplicate_score"] >= 0.70

        # Duplicate detector must be in contributing detectors
        assert any("duplicate" in d.lower() for d in dup1["contributing_detectors"])
        assert any("duplicate" in d.lower() for d in dup2["contributing_detectors"])

    def test_risk_tier_canonical_thresholds(self, executed_session):
        """
        Verify canonical tier thresholds across all results:
        - HIGH: composite_score >= 0.70
        - MEDIUM: 0.40 <= composite_score < 0.70
        - LOW: composite_score < 0.40
        """
        _, _, result = executed_session

        for row in result.results:
            score = float(row["composite_score"])
            tier = row["risk_tier"]

            if score >= 0.70:
                assert tier == "HIGH", f"Score {score} classified as {tier}, expected HIGH"
            elif score >= 0.40:
                assert tier == "MEDIUM", f"Score {score} classified as {tier}, expected MEDIUM"
            else:
                assert tier == "LOW", f"Score {score} classified as {tier}, expected LOW"

    def test_composite_score_bounded_in_zero_to_one(self, executed_session):
        """All composite scores must be strictly within [0.0, 1.0]."""
        _, _, result = executed_session
        for row in result.results:
            score = row["composite_score"]
            assert 0.0 <= score <= 1.0, f"Composite score {score} out of bounds [0.0, 1.0]!"

    def test_detector_alias_columns_consistency(self, executed_session):
        """Verify alias column pairs are strictly identical: (if_score, isolation_forest_score), etc."""
        _, _, result = executed_session
        for row in result.results:
            assert row["isolation_forest_score"] == row["if_score"]
            assert row["isolation_forest_flagged"] == row["if_flagged"]
            assert row["duplicate_score"] == row["dup_score"]
            assert row["duplicate_flagged"] == row["dup_flagged"]
            assert row["benford_score"] == row["ben_score"]
            assert row["benford_flagged"] == row["ben_flagged"]


# ============================================================================
# 4. SUMMARY STATISTICS CONSISTENCY
# ============================================================================

class TestSummaryStatisticsConsistency:
    """Verifies mathematical consistency of summary metrics across all dimensions."""

    def test_risk_tier_sum_equals_total_transactions(self, executed_session):
        """Mathematical invariant: high_risk_count + medium_risk_count + low_risk_count == total_transactions."""
        _, input_df, result = executed_session
        s = result.summary

        assert s["total_transactions"] == len(input_df)
        total_sum = s["high_risk_count"] + s["medium_risk_count"] + s["low_risk_count"]
        assert total_sum == s["total_transactions"], (
            f"Risk tier count sum ({total_sum}) != total_transactions ({s['total_transactions']})"
        )

    def test_flagged_transactions_consistency(self, executed_session):
        """Summary flagged_transactions must equal high_risk_count + medium_risk_count."""
        _, _, result = executed_session
        s = result.summary

        assert s["flagged_transactions"] == s["high_risk_count"] + s["medium_risk_count"]
        assert result.flagged_transactions == s["flagged_transactions"]

    def test_detector_counts_match_row_level_flags(self, executed_session):
        """Summary detector_counts must match the exact count of flagged rows in results."""
        _, _, result = executed_session
        s = result.summary
        det_counts = s["detector_counts"]

        if_flagged_actual = sum(1 for r in result.results if r["isolation_forest_flagged"])
        dup_flagged_actual = sum(1 for r in result.results if r["duplicate_flagged"])
        ben_flagged_actual = sum(1 for r in result.results if r["benford_flagged"])

        assert det_counts["isolation_forest"] == if_flagged_actual
        assert det_counts["duplicate_detector"] == dup_flagged_actual
        assert det_counts["benford_detector"] == ben_flagged_actual

    def test_total_flagged_amount_consistency(self, executed_session):
        """Summary total_flagged_amount must equal sum of amounts for HIGH and MEDIUM risk transactions."""
        _, _, result = executed_session
        s = result.summary

        expected_amount = sum(
            float(r["amount"]) for r in result.results
            if r["risk_tier"] in ("HIGH", "MEDIUM")
        )
        assert round(s["total_flagged_amount"], 2) == round(expected_amount, 2)


# ============================================================================
# 5. EXPLAINABILITY GENERATION
# ============================================================================

class TestExplainabilityGeneration:
    """Verifies SHAP TreeExplainer integration and CA-readable narrative generation."""

    def test_flagged_transactions_have_non_empty_ml_explanation(self, executed_session):
        """Every flagged transaction must have a non-empty, detailed ml_explanation."""
        _, _, result = executed_session

        flagged_rows = [r for r in result.results if r["is_flagged"]]
        assert len(flagged_rows) > 0, "Expected at least one flagged transaction in test dataset!"

        for row in flagged_rows:
            expl = row.get("ml_explanation")
            assert expl is not None, f"Transaction {row['transaction_id']} has None ml_explanation"
            assert isinstance(expl, str), f"ml_explanation is not a string for {row['transaction_id']}"
            assert len(expl.strip()) > 20, f"ml_explanation too short for {row['transaction_id']}: '{expl}'"
            assert row["transaction_id"] in expl or "Transaction" in expl

    def test_explain_with_shap_called_and_generates_top_features(self):
        """
        Verify that explain_with_shap is called during run_analysis and
        returns a dictionary with non-empty 'top_features' for the flagged outlier.
        """
        df = _build_test_dataset(n_normal=15)
        session_id = create_session()
        save_dataframe(session_id, df)

        captured_shap_results: Dict[str, Dict[str, Any]] = {}
        orig_explain = explainer_module.explain_with_shap

        def spy_explain_with_shap(model, features_df, tx_id):
            res = orig_explain(model, features_df, tx_id)
            captured_shap_results[str(tx_id)] = res
            return res

        with patch.object(orch_module, "explain_with_shap", side_effect=spy_explain_with_shap):
            result = run_analysis(session_id)

        # Verify explain_with_shap was executed for the spike anomaly
        assert "TX_ANOMALY_SPIKE" in captured_shap_results
        spike_shap = captured_shap_results["TX_ANOMALY_SPIKE"]

        # Verify SHAP output structure
        assert "top_features" in spike_shap
        assert len(spike_shap["top_features"]) > 0
        assert "features" in spike_shap
        assert len(spike_shap["features"]) == 17  # All 17 MODEL_FEATURE_COLUMNS

        # For an extreme amount outlier, amount or amount ratios must be in top features
        top_names = spike_shap["top_features"]
        assert any(col in top_names for col in [
            "amount", "log_amount", "amount_to_vendor_mean_ratio",
            "amount_to_vendor_median_ratio", "vendor_amount_zscore",
        ]), f"Amount features not found in top_features: {top_names}"

    def test_ml_explanation_no_forbidden_accusatory_terms(self, executed_session):
        """Audit regulatory guardrail: explanations must never contain accusatory or criminal vocabulary."""
        _, _, result = executed_session

        forbidden_words = ["fraud", "criminal", "guilty", "theft", "scam", "crime"]
        for row in result.results:
            expl = row.get("ml_explanation", "").lower()
            for word in forbidden_words:
                assert word not in expl, f"Forbidden word '{word}' found in ml_explanation for {row['transaction_id']}!"

    def test_unflagged_normal_transactions_have_explanation(self, executed_session):
        """Normal, unflagged transactions must have baseline confirmation explanations."""
        _, _, result = executed_session
        normal_rows = [r for r in result.results if not r["is_flagged"]]
        for row in normal_rows:
            expl = row.get("ml_explanation", "")
            assert len(expl) > 10
            assert "standard" in expl.lower() or "baseline" in expl.lower() or "normal" in expl.lower() or "conforms" in expl.lower()

    @pytest.mark.xfail(
        strict=False,
        reason="DEF-02: Orchestrator generates SHAP top_features via explain_with_shap but drops them from results_rows",
    )
    def test_orchestrator_persists_shap_top_features_defect_audit(self, executed_session):
        """
        Forensic Defect Verification:
        explain_with_shap returns top_features, but analysis_orchestrator.py does not
        include 'shap_top_features' in results_rows (unlike orchestration.py:153).
        """
        _, _, result = executed_session
        spike_row = next(r for r in result.results if r["transaction_id"] == "TX_ANOMALY_SPIKE")
        assert "shap_top_features" in spike_row, (
            "DEF-02 CONFIRMED: 'shap_top_features' is missing from orchestrator results_rows!"
        )
        assert len(spike_row["shap_top_features"]) > 0


# ============================================================================
# 6. ERROR HANDLING & LIFECYCLE RESILIENCE
# ============================================================================

class TestErrorHandlingAndResilience:
    """Verifies robust exception handling, status transitions, and input validation."""

    def test_missing_session_raises_keyerror(self):
        """Attempting to run analysis on an uncreated/non-existent session must raise KeyError."""
        with pytest.raises(KeyError, match="not found"):
            run_analysis("session_that_does_not_exist_xyz")

    def test_empty_dataframe_raises_valueerror_and_sets_status_failed(self):
        """Session containing an empty DataFrame raises ValueError and transitions status to 'failed'."""
        session_id = create_session({"source": "empty.csv"})
        empty_df = pd.DataFrame(columns=[
            "transaction_id", "entry_date", "account_head",
            "counterparty_name", "amount", "debit_credit",
        ])
        save_dataframe(session_id, empty_df)

        with pytest.raises(ValueError, match="empty DataFrame"):
            run_analysis(session_id)

        assert get_session_status(session_id) == "failed"

    def test_status_lifecycle_normal_flow(self):
        """Session status progresses from 'ready' -> 'running' -> 'completed'."""
        df = _build_test_dataset(n_normal=15)
        session_id = create_session()
        save_dataframe(session_id, df)
        assert get_session_status(session_id) == "ready"

        observed_statuses: List[str] = []

        # Intercept load_dataframe to check status mid-execution
        orig_load = store_module.load_dataframe
        def check_status_during_load(sid):
            observed_statuses.append(get_session_status(sid))
            return orig_load(sid)

        with patch.object(orch_module, "load_dataframe", side_effect=check_status_during_load):
            result = run_analysis(session_id)

        assert "running" in observed_statuses, "Session status was not set to 'running' during execution!"
        assert get_session_status(session_id) == "completed"
        assert result.session_id == session_id

    @pytest.mark.xfail(
        strict=False,
        reason="DEF-04: Orchestrator lacks global try-except around ML pipeline; fails to set 'failed' status on error",
    )
    def test_orchestrator_failure_state_handling_defect_audit(self):
        """
        Forensic Defect Verification (DEF-04):
        If an exception occurs during feature engineering or model training,
        run_analysis must catch and set session status to 'failed'.
        Currently, lines 73-223 lack try-except, leaving session stuck in 'running'.
        """
        df = _build_test_dataset(n_normal=15)
        session_id = create_session()
        save_dataframe(session_id, df)

        with patch.object(orch_module, "engineer_features", side_effect=RuntimeError("Simulated ML engine crash")):
            with pytest.raises(RuntimeError, match="Simulated ML engine crash"):
                run_analysis(session_id)

        current_status = get_session_status(session_id)
        assert current_status == "failed", (
            f"DEF-04 CONFIRMED: Pipeline crashed but session remained stuck in '{current_status}' instead of 'failed'!"
        )


# ============================================================================
# 7. FORENSIC AUDIT DEFECTS
# ============================================================================

class TestForensicAuditDefects:
    """Verifies known forensic defects documented in MASTER_VERIFICATION_REPORT."""

    @pytest.mark.xfail(
        strict=False,
        reason="DEF-02: Orchestrator drops canonical audit fields 'reference_no' and 'description'",
    )
    def test_canonical_fields_reference_no_and_description_preservation(self, executed_session):
        """
        Forensic Defect Verification (DEF-02):
        Input DataFrame includes 'reference_no' and 'description'.
        Orchestrator drops them in results_rows (line 175), causing null values
        in GET /api/results and GET /api/transactions drill-down.
        """
        _, input_df, result = executed_session
        stored_df = load_results(result.session_id)

        assert "reference_no" in stored_df.columns, (
            "DEF-02 CONFIRMED: 'reference_no' was omitted from results DataFrame!"
        )
        assert "description" in stored_df.columns, (
            "DEF-02 CONFIRMED: 'description' was omitted from results DataFrame!"
        )

        spike_row = next(r for r in result.results if r["transaction_id"] == "TX_ANOMALY_SPIKE")
        assert spike_row.get("reference_no") == "REF-SPIKE-999"
        assert spike_row.get("description") == "Urgent executive supply purchase"

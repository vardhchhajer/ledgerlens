"""
Comprehensive QA Test Suite for Functions 18 & 19: SHAP & ML Explanations
========================================================================
Agent 5: SHAP & ML Explanation QA

Functions Under Test:
- Function 18: explain_with_shap(model, features_df, transaction_id)
- Function 19: generate_ml_explanation(shap_values, transaction)

Verification Requirements:
1. SHAP TreeExplainer feature alignment and dimension matching:
   - 1:1 dimension correspondence with model.feature_names (17 features).
   - Feature value accuracy matching source DataFrame rows.
   - Immunity to DataFrame column reordering and extraneous metadata columns.
2. Tree path interpretation:
   - Shorter path (negative SHAP on anomaly) maps correctly to positive anomaly_contribution.
   - Exact mathematical identity: anomaly_contribution == -shap_value.
   - Outliers have negative SHAP (shorter path) yielding positive anomaly contribution.
   - Inliers have positive or near-zero SHAP yielding non-positive contribution.
3. Top-contributing features sorted descending by anomaly_contribution:
   - Monotonic descending order validation across all returned features.
   - top_features list precisely aligns with the first 3 sorted feature names.
   - Artificial extreme outlier correctly elevates amount-related features to top ranks.
   - Deterministic ranking across multiple repeated invocations.
4. Plain-English explanation generation:
   - Objective, non-accusatory tone tailored for Chartered Accountants.
   - ZERO occurrences of prohibited terms: 'fraud', 'fraudulent', 'criminal', 'guilty', 'illegal'.
   - Accurate citation of amounts (currency formatting), counterparty, and account head.
   - Accurate citation of ratios and z-scores matching top feature descriptions.
   - Multi-feature joining with proper grammar ('; and ').
5. Edge cases:
   - Normal inlier transaction (baseline conformity explanation).
   - Extreme outlier transaction (multi-driver detection).
   - Missing transaction metadata (None, empty dict, missing fields).
   - Invalid transaction ID (KeyError), empty DataFrame (ValueError), invalid types (TypeError).
6. Known defects and phrasing violation verification:
   - DEF-03: Capitalized prohibited terms leaking due to case-sensitive replace.
   - Missing 'illegal' in forbidden terms list.
   - Mutilated word replacement ('fraudulent' -> 'unusual patternulent').
   - NaN amount formatting ('for nan').
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import pytest
import shap

from backend.app.detectors.isolation_forest import (
    IsolationForestWrapper,
    train_isolation_forest,
)
from backend.app.processing.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    engineer_features,
)
from backend.app.scoring.explainer import (
    _FEATURE_DESCRIPTIONS,
    explain_with_shap,
    generate_ml_explanation,
)


PROHIBITED_TERMS: List[str] = [
    "fraud",
    "fraudulent",
    "criminal",
    "guilty",
    "illegal",
]


@pytest.fixture(scope="module")
def audit_dataset_and_model():
    """
    Module-scoped fixture building a realistic audit dataset with:
    - 30 standard inlier transactions (Office Supplies, Stationery Mart, amount 150-250)
    - 1 extreme amount outlier (TX_OUTLIER_AMT, amount 2,500,000, New Vendor)
    - 1 month-end outlier (TX_OUTLIER_DATE, amount 180, posted on month-end 2025-03-31)
    - 1 high z-score outlier within known vendor (TX_OUTLIER_ZSCORE, amount 12,000 vs 200 mean)
    """
    rows = []
    # 30 standard inliers
    for i in range(30):
        rows.append({
            "transaction_id": f"TX_IN_{i:03d}",
            "entry_date": f"2025-03-{(i % 20) + 1:02d}",
            "account_head": "Office Supplies",
            "counterparty_name": "Stationery Mart",
            "amount": 150.0 + float(i * 2),
            "debit_credit": "Dr",
        })

    # Extreme amount outlier
    rows.append({
        "transaction_id": "TX_OUTLIER_AMT",
        "entry_date": "2025-03-15",
        "account_head": "Special Consulting",
        "counterparty_name": "Acme Global Solutions",
        "amount": 2_500_000.0,
        "debit_credit": "Dr",
    })

    # Month-end timing outlier
    rows.append({
        "transaction_id": "TX_OUTLIER_DATE",
        "entry_date": "2025-03-31",
        "account_head": "Travel Expenses",
        "counterparty_name": "City Transport Corp",
        "amount": 180.0,
        "debit_credit": "Dr",
    })

    # High variance within existing vendor
    rows.append({
        "transaction_id": "TX_OUTLIER_ZSCORE",
        "entry_date": "2025-03-18",
        "account_head": "Office Supplies",
        "counterparty_name": "Stationery Mart",
        "amount": 12_000.0,
        "debit_credit": "Dr",
    })

    raw_df = pd.DataFrame(rows)
    features_df = engineer_features(raw_df)
    model = train_isolation_forest(features_df, contamination=0.08, random_state=42)

    return model, features_df, raw_df


# ============================================================================
# 1. SHAP TreeExplainer Feature Alignment and Dimension Matching
# ============================================================================

class TestShapFeatureAlignmentAndDimensions:
    """Verifies SHAP TreeExplainer 1:1 feature alignment, ordering, and dimensions."""

    def test_feature_dimension_exact_match(self, audit_dataset_and_model):
        """Result features count exactly matches the 17 trained model features."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        assert len(res["features"]) == len(MODEL_FEATURE_COLUMNS)
        assert len(res["features"]) == len(model.feature_names)
        assert len(model.feature_names) == 17

    def test_feature_names_set_equality(self, audit_dataset_and_model):
        """Set of feature names returned in explanation strictly equals model feature names."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        res_feature_names = {f["feature_name"] for f in res["features"]}
        expected_feature_names = set(model.feature_names)
        assert res_feature_names == expected_feature_names

    def test_feature_values_1to1_data_alignment(self, audit_dataset_and_model):
        """Every feature value in explanation exactly matches rounded value in features_df."""
        model, features_df, _ = audit_dataset_and_model
        tx_id = "TX_OUTLIER_AMT"
        res = explain_with_shap(model, features_df, tx_id)

        tx_row = features_df[features_df["transaction_id"] == tx_id].iloc[0]
        for item in res["features"]:
            fname = item["feature_name"]
            expected_val = round(float(tx_row[fname]), 4)
            assert item["feature_value"] == expected_val, (
                f"Mismatch for feature {fname}: expected {expected_val}, got {item['feature_value']}"
            )

    def test_top_features_list_dimension_and_membership(self, audit_dataset_and_model):
        """top_features contains exactly 3 features that match first 3 entries in features list."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        assert "top_features" in res
        assert isinstance(res["top_features"], list)
        assert len(res["top_features"]) == 3
        expected_top = [f["feature_name"] for f in res["features"][:3]]
        assert res["top_features"] == expected_top

    def test_robustness_to_column_shuffling(self, audit_dataset_and_model):
        """Feature extraction succeeds even when features_df column order is shuffled."""
        model, features_df, _ = audit_dataset_and_model

        # Permute columns
        shuffled_cols = list(features_df.columns)
        np.random.default_rng(123).shuffle(shuffled_cols)
        shuffled_df = features_df[shuffled_cols].copy()

        res_original = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")
        res_shuffled = explain_with_shap(model, shuffled_df, "TX_OUTLIER_AMT")

        assert res_original["base_value"] == res_shuffled["base_value"]
        assert res_original["top_features"] == res_shuffled["top_features"]
        for f1, f2 in zip(res_original["features"], res_shuffled["features"]):
            assert f1["feature_name"] == f2["feature_name"]
            assert f1["feature_value"] == f2["feature_value"]
            assert f1["shap_value"] == f2["shap_value"]
            assert f1["anomaly_contribution"] == f2["anomaly_contribution"]

    def test_robustness_with_extra_metadata_columns(self, audit_dataset_and_model):
        """Extra columns in features_df do not interfere with feature extraction or dimensions."""
        model, features_df, _ = audit_dataset_and_model
        enriched_df = features_df.copy()
        enriched_df["extra_text"] = "Sample note"
        enriched_df["extra_num"] = 999.9

        res = explain_with_shap(model, enriched_df, "TX_OUTLIER_AMT")
        assert len(res["features"]) == len(MODEL_FEATURE_COLUMNS)
        assert "extra_text" not in [f["feature_name"] for f in res["features"]]
        assert "extra_num" not in [f["feature_name"] for f in res["features"]]

    def test_tree_explainer_base_value_fidelity(self, audit_dataset_and_model):
        """Base value reported in explanation matches SHAP TreeExplainer expected_value."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        explainer = shap.TreeExplainer(model.model)
        expected_val = explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            expected_base = round(float(expected_val[0]), 4)
        else:
            expected_base = round(float(expected_val), 4)

        assert res["base_value"] == expected_base


# ============================================================================
# 2. Tree Path Interpretation (Shorter Path -> Positive Anomaly Contribution)
# ============================================================================

class TestTreePathInterpretation:
    """Verifies shorter path (negative SHAP) maps correctly to positive anomaly_contribution."""

    def test_exact_mathematical_negation_identity(self, audit_dataset_and_model):
        """For every feature, anomaly_contribution == round(-shap_value, 4)."""
        model, features_df, _ = audit_dataset_and_model

        for tx_id in ["TX_OUTLIER_AMT", "TX_OUTLIER_DATE", "TX_IN_000"]:
            res = explain_with_shap(model, features_df, tx_id)
            for item in res["features"]:
                expected_contrib = round(-item["shap_value"], 4)
                assert item["anomaly_contribution"] == expected_contrib, (
                    f"Violation on {item['feature_name']}: "
                    f"shap={item['shap_value']}, contrib={item['anomaly_contribution']}"
                )

    def test_outlier_shorter_path_produces_positive_contribution(self, audit_dataset_and_model):
        """
        In Isolation Forest, anomalies are isolated in fewer splits (shorter path).
        TreeExplainer assigns negative SHAP to features that reduce path length below base_value.
        These features MUST have positive anomaly_contribution.
        """
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        # Top anomaly driver
        top_driver = res["features"][0]
        assert top_driver["anomaly_contribution"] > 0.0, (
            f"Expected positive anomaly_contribution for outlier top driver, got {top_driver['anomaly_contribution']}"
        )
        assert top_driver["shap_value"] < 0.0, (
            f"Expected negative SHAP value (shorter tree path) for outlier top driver, got {top_driver['shap_value']}"
        )

    def test_abs_importance_metric_integrity(self, audit_dataset_and_model):
        """abs_importance strictly equals round(abs(shap_value), 4)."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        for item in res["features"]:
            expected_abs = round(abs(item["shap_value"]), 4)
            assert item["abs_importance"] == expected_abs

    def test_inlier_longer_path_interpretation(self, audit_dataset_and_model):
        """
        For a typical inlier, features keep the sample deep in the tree (longer path).
        SHAP values are positive or neutral, leading to non-positive anomaly_contribution.
        """
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_IN_005")

        # Sum of anomaly contributions should be markedly lower for inlier than extreme outlier
        outlier_res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")
        outlier_sum = sum(f["anomaly_contribution"] for f in outlier_res["features"] if f["anomaly_contribution"] > 0)
        inlier_sum = sum(f["anomaly_contribution"] for f in res["features"] if f["anomaly_contribution"] > 0)

        assert outlier_sum > inlier_sum


# ============================================================================
# 3. Top-Contributing Features Sorting
# ============================================================================

class TestTopContributingFeaturesRanking:
    """Verifies that features are strictly sorted descending by anomaly_contribution."""

    def test_monotonic_descending_sort(self, audit_dataset_and_model):
        """Features list is monotonically non-increasing by anomaly_contribution."""
        model, features_df, _ = audit_dataset_and_model

        for tx_id in ["TX_OUTLIER_AMT", "TX_OUTLIER_DATE", "TX_OUTLIER_ZSCORE", "TX_IN_010"]:
            res = explain_with_shap(model, features_df, tx_id)
            contributions = [f["anomaly_contribution"] for f in res["features"]]

            for i in range(len(contributions) - 1):
                assert contributions[i] >= contributions[i + 1], (
                    f"Sorting violated in {tx_id} at index {i}: {contributions[i]} < {contributions[i + 1]}"
                )

    def test_amount_outlier_elevates_financial_features(self, audit_dataset_and_model):
        """2.5M outlier has amount, log_amount, or vendor ratio in top 3 anomaly drivers."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        top_names = res["top_features"]
        financial_features = {
            "amount",
            "log_amount",
            "amount_to_vendor_mean_ratio",
            "amount_to_vendor_median_ratio",
            "vendor_amount_zscore",
        }
        intersection = financial_features.intersection(top_names)
        assert len(intersection) >= 1, f"Expected financial feature in top 3, got: {top_names}"

    def test_ranking_determinism(self, audit_dataset_and_model):
        """Calling explain_with_shap 5 times yields identical feature ordering and values."""
        model, features_df, _ = audit_dataset_and_model
        tx_id = "TX_OUTLIER_AMT"

        first_run = explain_with_shap(model, features_df, tx_id)
        for _ in range(4):
            subsequent_run = explain_with_shap(model, features_df, tx_id)
            assert first_run["top_features"] == subsequent_run["top_features"]
            assert [f["anomaly_contribution"] for f in first_run["features"]] == [
                f["anomaly_contribution"] for f in subsequent_run["features"]
            ]


# ============================================================================
# 4. Plain-English Explanation Generation (Tone, Vocabulary, Citations)
# ============================================================================

class TestPlainEnglishExplanationGeneration:
    """Verifies plain-English narrative tone, zero prohibited terms, and evidence citations."""

    def test_objective_ca_tailored_tone(self, audit_dataset_and_model):
        """
        Narrative uses objective statistical phrasing suitable for Chartered Accountants.
        Starts with 'Transaction <ID> ... was flagged by the unsupervised anomaly model because...'
        """
        model, features_df, raw_df = audit_dataset_and_model
        tx_id = "TX_OUTLIER_AMT"
        shap_res = explain_with_shap(model, features_df, tx_id)
        tx_meta = raw_df[raw_df["transaction_id"] == tx_id].iloc[0]

        narrative = generate_ml_explanation(shap_res, tx_meta)

        assert narrative.startswith("Transaction TX_OUTLIER_AMT")
        assert "was flagged by the unsupervised anomaly model because" in narrative
        assert "unsupervised anomaly model" in narrative
        # Avoid non-professional emotional words
        emotional_words = ["terrible", "suspiciously bad", "corrupt", "evil", "shady"]
        for word in emotional_words:
            assert word not in narrative.lower()

    def test_zero_prohibited_terms_on_standard_data(self, audit_dataset_and_model):
        """
        ZERO occurrences of prohibited terms:
        'fraud', 'fraudulent', 'criminal', 'guilty', 'illegal'
        across all transactions in the audit dataset.
        """
        model, features_df, raw_df = audit_dataset_and_model

        for tx_id in raw_df["transaction_id"]:
            shap_res = explain_with_shap(model, features_df, tx_id)
            tx_meta = raw_df[raw_df["transaction_id"] == tx_id].iloc[0]
            narrative = generate_ml_explanation(shap_res, tx_meta)
            lower_text = narrative.lower()

            for term in PROHIBITED_TERMS:
                assert term not in lower_text, (
                    f"Prohibited term '{term}' found in explanation for {tx_id}: '{narrative}'"
                )

    def test_accurate_citation_of_amount_formatting(self, audit_dataset_and_model):
        """Amount is accurately formatted with thousands commas and 2 decimals."""
        model, features_df, raw_df = audit_dataset_and_model
        tx_id = "TX_OUTLIER_AMT"
        shap_res = explain_with_shap(model, features_df, tx_id)
        tx_meta = raw_df[raw_df["transaction_id"] == tx_id].iloc[0]

        narrative = generate_ml_explanation(shap_res, tx_meta)
        assert "for 2,500,000.00" in narrative

    def test_accurate_citation_of_counterparty_and_account(self, audit_dataset_and_model):
        """Counterparty name and account head are properly quoted in explanation subject."""
        model, features_df, raw_df = audit_dataset_and_model
        tx_id = "TX_OUTLIER_AMT"
        shap_res = explain_with_shap(model, features_df, tx_id)
        tx_meta = raw_df[raw_df["transaction_id"] == tx_id].iloc[0]

        narrative = generate_ml_explanation(shap_res, tx_meta)
        assert "with 'Acme Global Solutions'" in narrative
        assert "under account 'Special Consulting'" in narrative

    def test_accurate_citation_of_ratios_and_zscore_descriptions(self, audit_dataset_and_model):
        """
        When ratios or z-scores are top drivers, their standardized CA descriptions
        are accurately incorporated into the narrative.
        """
        # Test synthetic SHAP output where vendor_amount_zscore is top driver
        synthetic_shap = {
            "transaction_id": "TX_TEST_Z",
            "features": [
                {"feature_name": "vendor_amount_zscore", "anomaly_contribution": 1.8},
                {"feature_name": "amount_to_vendor_mean_ratio", "anomaly_contribution": 1.2},
            ],
        }
        tx_meta = {"amount": 50000.0, "counterparty_name": "Vendor X"}

        narrative = generate_ml_explanation(synthetic_shap, tx_meta)

        assert _FEATURE_DESCRIPTIONS["vendor_amount_zscore"] in narrative
        assert _FEATURE_DESCRIPTIONS["amount_to_vendor_mean_ratio"] in narrative
        assert "; and " in narrative

    def test_multi_feature_reasons_formatting(self):
        """Multiple anomaly reasons are cleanly conjoined with '; and '."""
        shap_val = {
            "transaction_id": "TX_MULTI",
            "features": [
                {"feature_name": "amount", "anomaly_contribution": 2.1},
                {"feature_name": "pair_transaction_count", "anomaly_contribution": 1.4},
                {"feature_name": "is_month_end", "anomaly_contribution": 0.9},
            ],
        }
        narrative = generate_ml_explanation(shap_val)

        assert narrative.count("; and ") == 2
        assert _FEATURE_DESCRIPTIONS["amount"] in narrative
        assert _FEATURE_DESCRIPTIONS["pair_transaction_count"] in narrative
        assert _FEATURE_DESCRIPTIONS["is_month_end"] in narrative


# ============================================================================
# 5. Edge Cases
# ============================================================================

class TestEdgeCases:
    """Verifies edge cases across inliers, outliers, missing metadata, and invalid IDs."""

    def test_normal_inlier_transaction_conforms_baseline(self, audit_dataset_and_model):
        """
        A normal inlier transaction with non-positive anomaly contributions generates
        a conformity message rather than an anomaly alert.
        """
        model, features_df, raw_df = audit_dataset_and_model
        # Synthetic inlier with zero/negative anomaly contributions
        inlier_shap = {
            "transaction_id": "TX_IN_CLEAN",
            "features": [
                {"feature_name": "amount", "anomaly_contribution": -0.15},
                {"feature_name": "log_amount", "anomaly_contribution": -0.05},
                {"feature_name": "vendor_amount_zscore", "anomaly_contribution": 0.0},
            ],
        }
        tx_meta = raw_df[raw_df["transaction_id"] == "TX_IN_000"].iloc[0]

        narrative = generate_ml_explanation(inlier_shap, tx_meta)
        assert "conforms to standard behavioral baselines" in narrative
        assert "no significant statistical anomalies detected" in narrative
        assert "was flagged by the unsupervised anomaly model" not in narrative

    def test_extreme_outlier_transaction(self, audit_dataset_and_model):
        """Extreme outlier with 2.5M amount correctly identifies drivers and generates alert."""
        model, features_df, _ = audit_dataset_and_model
        res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        assert len(res["top_features"]) == 3
        # Anomaly contributions for top features must be positive
        positive_contribs = [f for f in res["features"] if f["anomaly_contribution"] > 0]
        assert len(positive_contribs) >= 1

        narrative = generate_ml_explanation(res)
        assert "was flagged by the unsupervised anomaly model" in narrative

    def test_missing_transaction_metadata_none(self, audit_dataset_and_model):
        """Passing transaction=None produces a valid, complete explanation string."""
        model, features_df, _ = audit_dataset_and_model
        shap_res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        narrative = generate_ml_explanation(shap_res, transaction=None)
        assert isinstance(narrative, str)
        assert narrative.startswith("Transaction TX_OUTLIER_AMT")
        assert len(narrative) > 30

    def test_missing_transaction_metadata_empty_dict(self, audit_dataset_and_model):
        """Passing transaction={} produces a valid, complete explanation string."""
        model, features_df, _ = audit_dataset_and_model
        shap_res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        narrative = generate_ml_explanation(shap_res, transaction={})
        assert isinstance(narrative, str)
        assert narrative.startswith("Transaction TX_OUTLIER_AMT")
        assert len(narrative) > 30

    def test_partial_transaction_metadata(self, audit_dataset_and_model):
        """Partial metadata with only amount or only vendor formats correctly without crashing."""
        model, features_df, _ = audit_dataset_and_model
        shap_res = explain_with_shap(model, features_df, "TX_OUTLIER_AMT")

        # Only amount
        narrative_amt = generate_ml_explanation(shap_res, {"amount": 4200.5})
        assert "for 4,200.50" in narrative_amt
        assert "with '" not in narrative_amt

        # Only counterparty
        narrative_vendor = generate_ml_explanation(shap_res, {"counterparty_name": "OnlyVendor"})
        assert "with 'OnlyVendor'" in narrative_vendor
        assert "for " not in narrative_vendor

        # Only account head
        narrative_acct = generate_ml_explanation(shap_res, {"account_head": "OnlyAccount"})
        assert "under account 'OnlyAccount'" in narrative_acct

    def test_invalid_transaction_id_raises_key_error(self, audit_dataset_and_model):
        """Non-existent transaction ID in explain_with_shap raises KeyError."""
        model, features_df, _ = audit_dataset_and_model

        with pytest.raises(KeyError, match="not found in features_df"):
            explain_with_shap(model, features_df, "TX_NON_EXISTENT_999")

        with pytest.raises(KeyError, match="not found in features_df"):
            explain_with_shap(model, features_df, "")

    def test_invalid_model_type_raises_type_error(self, audit_dataset_and_model):
        """Non-IsolationForestWrapper model raises TypeError."""
        _, features_df, _ = audit_dataset_and_model

        with pytest.raises(TypeError, match="Expected IsolationForestWrapper"):
            explain_with_shap("not_a_model", features_df, "TX_IN_000")  # type: ignore

        with pytest.raises(TypeError, match="Expected IsolationForestWrapper"):
            explain_with_shap(None, features_df, "TX_IN_000")  # type: ignore

    def test_invalid_features_df_type_raises_type_error(self, audit_dataset_and_model):
        """Non-DataFrame features_df raises TypeError."""
        model, _, _ = audit_dataset_and_model

        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            explain_with_shap(model, [{"transaction_id": "TX1"}], "TX1")  # type: ignore

        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            explain_with_shap(model, None, "TX1")  # type: ignore

    def test_empty_dataframe_raises_value_error(self, audit_dataset_and_model):
        """Empty DataFrame raises ValueError."""
        model, features_df, _ = audit_dataset_and_model
        empty_df = pd.DataFrame(columns=features_df.columns)

        with pytest.raises(ValueError, match="empty DataFrame"):
            explain_with_shap(model, empty_df, "TX_IN_000")

    def test_missing_transaction_id_column_raises_value_error(self, audit_dataset_and_model):
        """DataFrame missing 'transaction_id' column raises ValueError."""
        model, features_df, _ = audit_dataset_and_model
        no_id_df = features_df.drop(columns=["transaction_id"])

        with pytest.raises(ValueError, match="features_df must contain 'transaction_id' column"):
            explain_with_shap(model, no_id_df, "TX_IN_000")

    def test_missing_feature_columns_raises_value_error(self, audit_dataset_and_model):
        """DataFrame missing trained model feature columns raises ValueError."""
        model, features_df, _ = audit_dataset_and_model
        missing_feat_df = features_df.drop(columns=["amount", "log_amount"])

        with pytest.raises(ValueError, match="features_df is missing model features"):
            explain_with_shap(model, missing_feat_df, "TX_IN_000")

    def test_generate_ml_explanation_invalid_shap_values_type(self):
        """Passing non-dict and non-None to generate_ml_explanation raises TypeError."""
        with pytest.raises(TypeError, match="Expected shap_values to be a dict"):
            generate_ml_explanation("not_a_dict")  # type: ignore

        with pytest.raises(TypeError, match="Expected shap_values to be a dict"):
            generate_ml_explanation([1, 2, 3])  # type: ignore

    def test_generate_ml_explanation_none_or_empty_dict(self):
        """Passing None or empty dict returns safe default message."""
        res_none = generate_ml_explanation(None)
        assert isinstance(res_none, str)
        assert "Transaction shows normal profile" in res_none

        res_empty = generate_ml_explanation({})
        assert isinstance(res_empty, str)
        assert "Transaction shows normal profile" in res_empty


# ============================================================================
# 6. Phrasing Vulnerabilities & Defect Analysis (Audit & Security Findings)
# ============================================================================

class TestDefectsAndPhrasingViolations:
    """
    Documents and verifies known defects and phrasing guardrail vulnerabilities
    identified during rigorous QA inspection of backend/app/scoring/explainer.py:

    1. DEF-03: Case-sensitive replace leaks capitalized forbidden terms into CA reports.
    2. Vocabulary Guardrail: prohibited terms are scrubbed case-insensitively.
    3. Word-boundary safety: 'fraudulent' is replaced as a whole word.
    4. NaN Amount Safety: missing amounts are omitted from the narrative.
    """

    def test_guardrail_scrubs_capitalized_forbidden_terms(self):
        """
        VULNERABILITY REPORT (DEF-03):
        Lines 218-221 of explainer.py use:
            term in explanation.lower()  # case-insensitive check
            explanation = explanation.replace(term, "unusual pattern")  # case-sensitive replace
        When term is 'fraud', explanation.replace('fraud', ...) does not replace 'Fraud'.
        Capitalized forbidden terms leak directly into CA audit reports.
        """
        shap_val = {
            "transaction_id": "TX_DEF03_A",
            "features": [{"feature_name": "amount", "anomaly_contribution": 1.5}],
        }
        # Counterparty contains capitalized forbidden terms
        tx_meta = {"counterparty_name": "Fraud Holdings Ltd", "amount": 50000.0}
        narrative = generate_ml_explanation(shap_val, tx_meta)

        assert "Fraud Holdings Ltd" not in narrative
        assert "unusual pattern Holdings Ltd" in narrative

    def test_guardrail_covers_illegal_language(self):
        """
        VULNERABILITY REPORT:
        The forbidden_terms list in explainer.py:218 is:
            ['fraud', 'fraudulent', 'crime', 'criminal', 'guilty', 'theft']
        It omits 'illegal'. A counterparty with 'illegal' in its name is never scrubbed.
        """
        shap_val = {
            "transaction_id": "TX_DEF_ILLEGAL",
            "features": [{"feature_name": "amount", "anomaly_contribution": 1.5}],
        }
        tx_meta = {"counterparty_name": "illegal logistics", "amount": 10000.0}
        narrative = generate_ml_explanation(shap_val, tx_meta)

        assert "illegal logistics" not in narrative
        assert "unusual pattern logistics" in narrative

    def test_guardrail_does_not_mutilate_words(self):
        """
        DEFECT REPORT:
        Because 'fraud' precedes 'fraudulent' in forbidden_terms:
        Replacing 'fraud' inside 'fraudulent' produces 'unusual patternulent'.
        """
        shap_val = {
            "transaction_id": "TX_DEF_MUTILATE",
            "features": [{"feature_name": "amount", "anomaly_contribution": 1.5}],
        }
        tx_meta = {"counterparty_name": "fraudulent supplier"}
        narrative = generate_ml_explanation(shap_val, tx_meta)

        assert "unusual patternulent" not in narrative
        assert "unusual pattern supplier" in narrative

    def test_nan_amount_is_omitted(self):
        """
        DEFECT REPORT:
        In explainer.py:191-195:
            if amount is not None:
                try: prefix_parts.append(f"for {float(amount):,.2f}")
        float(np.nan) or float('nan') evaluates to nan without raising ValueError/TypeError.
        This leads to the nonsensical phrase 'for nan' in the audit narrative.
        """
        shap_val = {
            "transaction_id": "TX_DEF_NAN",
            "features": [],
        }
        tx_meta = {"amount": float("nan")}
        narrative = generate_ml_explanation(shap_val, tx_meta)

        assert "for nan" not in narrative.lower()

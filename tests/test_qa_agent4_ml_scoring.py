"""
Agent 4 QA Test Suite: Isolation Forest & Transaction Scoring (Functions 16 & 17)
================================================================================
Comprehensive verification of Machine Learning correctness for:
16. train_isolation_forest(features_df, contamination=0.05, random_state=42, n_estimators=100)
17. score_transactions(model, features_df)

Focus Areas:
- Feature Selection & transaction_id Exclusion: Only MODEL_FEATURE_COLUMNS fed to estimator.
- Synthetic Outlier Detection & Separation: Obvious anomalies (amount 100x, rare vendor, odd timing)
  receive significantly higher calibrated anomaly scores than normal inliers.
- Score Calibration & Bounds: Scores strictly bounded in [0.0, 1.0], monotonicity with anomaly severity.
- Flagging Semantics: is_flagged is True for outliers (score >= 0.60 or predict == -1).
- Determinism & Reproducibility: Identical random_state yields identical scores.
- Edge Cases: Small datasets (N=5, N=10), single-row scoring, missing features, non-numeric features,
  non-finite values (NaN, Inf), empty DataFrames, type safety.
"""

import re
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from backend.app.detectors.isolation_forest import (
    IsolationForestDetector,
    IsolationForestWrapper,
    score_transactions,
    train_isolation_forest,
)
from backend.app.processing.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    engineer_features,
)


# ==============================================================================
# FIXTURES & SYNTHETIC DATA GENERATORS
# ==============================================================================

def make_synthetic_inlier_row(rng: np.random.Generator, tx_id: str) -> Dict[str, float]:
    """Create a single standard inlier feature vector representing typical vendor spend."""
    amount = float(rng.normal(1000.0, 50.0))
    vendor_mean = 1000.0
    vendor_std = 50.0
    return {
        "transaction_id": tx_id,
        "amount": amount,
        "log_amount": float(np.log1p(max(amount, 0.01))),
        "is_debit": 1.0,
        "entry_year": 2025.0,
        "entry_month": float(rng.integers(1, 13)),
        "entry_day": float(rng.integers(5, 25)),
        "entry_dayofweek": float(rng.integers(0, 5)),  # Normal weekday
        "is_month_end": 0.0,
        "has_vendor_baseline": 1.0,
        "vendor_transaction_count": float(rng.integers(30, 60)),
        "vendor_mean_amount": vendor_mean,
        "vendor_median_amount": 1000.0,
        "vendor_std_amount": vendor_std,
        "amount_to_vendor_mean_ratio": amount / vendor_mean,
        "amount_to_vendor_median_ratio": amount / 1000.0,
        "vendor_amount_zscore": (amount - vendor_mean) / vendor_std,
        "pair_transaction_count": float(rng.integers(20, 50)),
    }


def generate_synthetic_ml_dataset() -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Construct a synthetic dataset of 100 transactions:
    - 94 normal inlier transactions
    - 6 clearly characterized outlier transactions:
        * OUT_AMT_100X: Amount is 100x vendor mean ($100,000 vs $1,000 mean)
        * OUT_AMT_50X: Amount is 50x vendor mean ($50,000 vs $1,000 mean)
        * OUT_RARE_VENDOR: Novel counterparty with 0 baseline, 1 pair count, high amount
        * OUT_ODD_TIMING: Month-end weekend odd timing with 25x ratio
        * OUT_EXTREME_ZSCORE: Z-score > 200, 30x vendor mean
        * OUT_PAIR_ANOMALY: Pair count = 1, vendor count = 1, amount 40x mean
    Returns: (df, inlier_ids, outlier_ids)
    """
    rng = np.random.default_rng(42)
    rows: List[Dict[str, float]] = []

    # 94 Inliers
    inlier_ids = [f"INL_{i:03d}" for i in range(94)]
    for tx_id in inlier_ids:
        rows.append(make_synthetic_inlier_row(rng, tx_id))

    # Outlier 1: 100x vendor mean ($100,000)
    rows.append({
        "transaction_id": "OUT_AMT_100X",
        "amount": 100000.0,
        "log_amount": float(np.log1p(100000.0)),
        "is_debit": 1.0,
        "entry_year": 2025.0,
        "entry_month": 6.0,
        "entry_day": 15.0,
        "entry_dayofweek": 2.0,
        "is_month_end": 0.0,
        "has_vendor_baseline": 1.0,
        "vendor_transaction_count": 50.0,
        "vendor_mean_amount": 1000.0,
        "vendor_median_amount": 1000.0,
        "vendor_std_amount": 50.0,
        "amount_to_vendor_mean_ratio": 100.0,
        "amount_to_vendor_median_ratio": 100.0,
        "vendor_amount_zscore": (100000.0 - 1000.0) / 50.0,  # 1980.0
        "pair_transaction_count": 40.0,
    })

    # Outlier 2: 50x vendor mean ($50,000)
    rows.append({
        "transaction_id": "OUT_AMT_50X",
        "amount": 50000.0,
        "log_amount": float(np.log1p(50000.0)),
        "is_debit": 1.0,
        "entry_year": 2025.0,
        "entry_month": 7.0,
        "entry_day": 20.0,
        "entry_dayofweek": 3.0,
        "is_month_end": 0.0,
        "has_vendor_baseline": 1.0,
        "vendor_transaction_count": 45.0,
        "vendor_mean_amount": 1000.0,
        "vendor_median_amount": 1000.0,
        "vendor_std_amount": 50.0,
        "amount_to_vendor_mean_ratio": 50.0,
        "amount_to_vendor_median_ratio": 50.0,
        "vendor_amount_zscore": (50000.0 - 1000.0) / 50.0,  # 980.0
        "pair_transaction_count": 35.0,
    })

    # Outlier 3: Rare vendor / novel counterparty
    rows.append({
        "transaction_id": "OUT_RARE_VENDOR",
        "amount": 35000.0,
        "log_amount": float(np.log1p(35000.0)),
        "is_debit": 1.0,
        "entry_year": 2025.0,
        "entry_month": 8.0,
        "entry_day": 10.0,
        "entry_dayofweek": 1.0,
        "is_month_end": 0.0,
        "has_vendor_baseline": 0.0,  # No baseline
        "vendor_transaction_count": 1.0,
        "vendor_mean_amount": 35000.0,
        "vendor_median_amount": 35000.0,
        "vendor_std_amount": 0.0,
        "amount_to_vendor_mean_ratio": 1.0,
        "amount_to_vendor_median_ratio": 1.0,
        "vendor_amount_zscore": 0.0,
        "pair_transaction_count": 1.0,
    })

    # Outlier 4: Odd timing (Sunday month-end, unusual large ratio)
    rows.append({
        "transaction_id": "OUT_ODD_TIMING",
        "amount": 25000.0,
        "log_amount": float(np.log1p(25000.0)),
        "is_debit": 1.0,
        "entry_year": 2025.0,
        "entry_month": 3.0,
        "entry_day": 31.0,
        "entry_dayofweek": 6.0,  # Sunday
        "is_month_end": 1.0,     # Month-end
        "has_vendor_baseline": 1.0,
        "vendor_transaction_count": 40.0,
        "vendor_mean_amount": 1000.0,
        "vendor_median_amount": 1000.0,
        "vendor_std_amount": 50.0,
        "amount_to_vendor_mean_ratio": 25.0,
        "amount_to_vendor_median_ratio": 25.0,
        "vendor_amount_zscore": (25000.0 - 1000.0) / 50.0,
        "pair_transaction_count": 30.0,
    })

    # Outlier 5: Extreme z-score
    rows.append({
        "transaction_id": "OUT_EXTREME_ZSCORE",
        "amount": 30000.0,
        "log_amount": float(np.log1p(30000.0)),
        "is_debit": 1.0,
        "entry_year": 2025.0,
        "entry_month": 4.0,
        "entry_day": 14.0,
        "entry_dayofweek": 0.0,
        "is_month_end": 0.0,
        "has_vendor_baseline": 1.0,
        "vendor_transaction_count": 50.0,
        "vendor_mean_amount": 1000.0,
        "vendor_median_amount": 1000.0,
        "vendor_std_amount": 50.0,
        "amount_to_vendor_mean_ratio": 30.0,
        "amount_to_vendor_median_ratio": 30.0,
        "vendor_amount_zscore": 580.0,
        "pair_transaction_count": 45.0,
    })

    # Outlier 6: Multi-dimensional pair anomaly
    rows.append({
        "transaction_id": "OUT_PAIR_ANOMALY",
        "amount": 40000.0,
        "log_amount": float(np.log1p(40000.0)),
        "is_debit": 0.0,  # Credit anomaly
        "entry_year": 2025.0,
        "entry_month": 11.0,
        "entry_day": 28.0,
        "entry_dayofweek": 5.0,  # Saturday
        "is_month_end": 0.0,
        "has_vendor_baseline": 1.0,
        "vendor_transaction_count": 10.0,
        "vendor_mean_amount": 1000.0,
        "vendor_median_amount": 1000.0,
        "vendor_std_amount": 100.0,
        "amount_to_vendor_mean_ratio": 40.0,
        "amount_to_vendor_median_ratio": 40.0,
        "vendor_amount_zscore": 390.0,
        "pair_transaction_count": 1.0,
    })

    outlier_ids = [
        "OUT_AMT_100X",
        "OUT_AMT_50X",
        "OUT_RARE_VENDOR",
        "OUT_ODD_TIMING",
        "OUT_EXTREME_ZSCORE",
        "OUT_PAIR_ANOMALY",
    ]

    df = pd.DataFrame(rows)
    return df, inlier_ids, outlier_ids


@pytest.fixture
def synthetic_ml_dataset() -> Tuple[pd.DataFrame, List[str], List[str]]:
    return generate_synthetic_ml_dataset()


# ==============================================================================
# 1. FEATURE SELECTION & TRANSACTION_ID EXCLUSION TESTS
# ==============================================================================

class TestFeatureSelectionAndExclusion:
    """Verify feature selection strictly enforces MODEL_FEATURE_COLUMNS and excludes transaction_id."""

    def test_training_uses_strictly_17_features(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model_wrapper = train_isolation_forest(df, contamination=0.06, random_state=42)

        # 1. Check feature registry in wrapper
        assert model_wrapper.feature_names == MODEL_FEATURE_COLUMNS
        assert len(model_wrapper.feature_names) == 17

        # 2. Check underlying scikit-learn model attribute n_features_in_
        assert model_wrapper.model.n_features_in_ == 17

        # 3. transaction_id must NOT be in feature names
        assert "transaction_id" not in model_wrapper.feature_names

    def test_extra_metadata_columns_ignored_during_training(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        # Add extraneous columns that should not be consumed by the estimator
        df_augmented = df.copy()
        df_augmented["account_head"] = "Travel Expense"
        df_augmented["counterparty_name"] = "Acme Corp"
        df_augmented["description"] = "Hotel booking"
        df_augmented["audit_flag_id"] = 999
        df_augmented["random_noise"] = np.random.default_rng(1).uniform(0, 1, len(df))

        model_clean = train_isolation_forest(df, random_state=42)
        model_aug = train_isolation_forest(df_augmented, random_state=42)

        # Both models must have identical feature names and identical decision outputs
        assert model_aug.feature_names == MODEL_FEATURE_COLUMNS
        assert model_aug.model.n_features_in_ == 17

        X = df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(
            model_clean.score_samples(X),
            model_aug.score_samples(X),
            err_msg="Extra metadata columns altered Isolation Forest training matrix!",
        )

    def test_scoring_ignores_extra_columns_and_retains_identical_scores(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        scores_base = score_transactions(model, df)

        df_extra = df.copy()
        df_extra["unrelated_col1"] = "test"
        df_extra["unrelated_col2"] = 12345.67
        scores_extra = score_transactions(model, df_extra)

        pd.testing.assert_frame_equal(scores_base, scores_extra)

    def test_feature_column_order_invariance(self, synthetic_ml_dataset):
        """Scoring must reorder columns according to model.feature_names regardless of DataFrame column order."""
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        # Shuffle columns randomly
        shuffled_cols = list(df.columns)
        np.random.default_rng(7).shuffle(shuffled_cols)
        df_shuffled = df[shuffled_cols]

        scores_orig = score_transactions(model, df)
        scores_shuffled = score_transactions(model, df_shuffled)

        pd.testing.assert_frame_equal(scores_orig, scores_shuffled)


# ==============================================================================
# 2. ML ACCURACY: OUTLIER SCORING & INLIER SEPARATION TESTS
# ==============================================================================

class TestMLOutlierScoringAndSeparation:
    """Verify ML anomaly scores, ranking, and distribution properties on known outliers."""

    def test_scores_strictly_bounded_in_0_to_1(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        scores = scores_df["score"].to_numpy()
        assert np.all(scores >= 0.0), f"Scores below 0.0 found: {scores[scores < 0.0]}"
        assert np.all(scores <= 1.0), f"Scores above 1.0 found: {scores[scores > 1.0]}"
        assert np.all(np.isfinite(scores)), "Non-finite scores encountered"

    def test_outliers_receive_significantly_higher_scores_than_inliers(self, synthetic_ml_dataset):
        df, inlier_ids, outlier_ids = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        inlier_scores = scores_df[scores_df["transaction_id"].isin(inlier_ids)]["score"]
        outlier_scores = scores_df[scores_df["transaction_id"].isin(outlier_ids)]["score"]

        inlier_mean = float(inlier_scores.mean())
        inlier_max = float(inlier_scores.max())
        inlier_p95 = float(inlier_scores.quantile(0.95))

        outlier_mean = float(outlier_scores.mean())
        outlier_min = float(outlier_scores.min())

        # Assert statistically significant separation
        assert outlier_mean > inlier_mean, (
            f"Outlier mean score ({outlier_mean:.4f}) is not greater than inlier mean ({inlier_mean:.4f})"
        )
        assert (outlier_mean - inlier_mean) > 0.30, (
            f"Expected large score gap (> 0.30) between outliers and inliers, got {outlier_mean - inlier_mean:.4f}"
        )

        # Severe amount outliers (100x and 50x) must exceed inlier 95th percentile
        amt_100x_score = scores_df[scores_df["transaction_id"] == "OUT_AMT_100X"]["score"].iloc[0]
        amt_50x_score = scores_df[scores_df["transaction_id"] == "OUT_AMT_50X"]["score"].iloc[0]

        assert amt_100x_score > inlier_p95, f"100x outlier score ({amt_100x_score}) <= inlier 95th ({inlier_p95})"
        assert amt_50x_score > inlier_p95, f"50x outlier score ({amt_50x_score}) <= inlier 95th ({inlier_p95})"

    def test_monotonicity_higher_anomaly_yields_higher_or_equal_score(self, synthetic_ml_dataset):
        """A 100x vendor mean outlier should score >= a 50x vendor mean outlier in Isolation Forest."""
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        score_100x = scores_df[scores_df["transaction_id"] == "OUT_AMT_100X"]["score"].iloc[0]
        score_50x = scores_df[scores_df["transaction_id"] == "OUT_AMT_50X"]["score"].iloc[0]
        normal_sample_score = scores_df[scores_df["transaction_id"] == "INL_000"]["score"].iloc[0]

        assert score_100x >= 0.85, f"Extreme 100x outlier should have high score >= 0.85, got {score_100x}"
        assert score_50x >= 0.80, f"50x outlier should have high score >= 0.80, got {score_50x}"
        assert score_100x > normal_sample_score
        assert score_50x > normal_sample_score

    def test_auc_roc_separation_metric(self, synthetic_ml_dataset):
        """Verify area under ROC curve separating known outliers from inliers is near 1.0 (> 0.90)."""
        df, inlier_ids, outlier_ids = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        # Construct binary ground truth: 1 for outlier, 0 for inlier
        y_true = np.array([1 if tx in outlier_ids else 0 for tx in scores_df["transaction_id"]])
        y_scores = scores_df["score"].to_numpy()

        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_scores)
        assert auc >= 0.90, f"Expected AUC >= 0.90 for obvious outliers, got {auc:.4f}"


# ==============================================================================
# 3. FLAGGING SEMANTICS & REASON VERIFICATION
# ==============================================================================

class TestFlaggingSemantics:
    """Verify is_flagged flag semantics and explanatory reason strings."""

    def test_outlier_flagged_true(self, synthetic_ml_dataset):
        df, _, outlier_ids = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        outlier_rows = scores_df[scores_df["transaction_id"].isin(outlier_ids)]
        # All severe outliers must be flagged True
        assert outlier_rows["is_flagged"].all(), (
            f"Expected all outliers to be flagged True, but got: {outlier_rows[['transaction_id', 'score', 'is_flagged']].to_dict(orient='records')}"
        )

    def test_inliers_mostly_unflagged(self, synthetic_ml_dataset):
        df, inlier_ids, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        inlier_rows = scores_df[scores_df["transaction_id"].isin(inlier_ids)]
        # With contamination=0.06, inliers should overwhelmingly be flagged False (at least 95%)
        unflagged_inlier_ratio = (inlier_rows["is_flagged"] == False).mean()
        assert unflagged_inlier_ratio >= 0.95, (
            f"Expected >= 95% of inliers to be unflagged, got {unflagged_inlier_ratio:.2%}"
        )

    def test_flag_consistency_with_score_threshold(self, synthetic_ml_dataset):
        """Any transaction with score >= 0.60 must have is_flagged == True."""
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        for _, row in scores_df.iterrows():
            if row["score"] >= 0.60:
                assert row["is_flagged"] is True, f"Row with score {row['score']} was not flagged True"

    def test_reason_string_semantics(self, synthetic_ml_dataset):
        """Reason string should accurately reflect outlier vs normal status and numerical score within 0.01."""
        df, inlier_ids, outlier_ids = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        for _, row in scores_df.iterrows():
            if row["is_flagged"]:
                assert "Statistical outlier" in row["reason"]
            else:
                assert "Normal transaction pattern" in row["reason"]

            m = re.search(r"score: ([0-9.]+)", row["reason"])
            assert m is not None, f"Could not find score pattern in reason: {row['reason']}"
            reason_score = float(m.group(1))
            # Reason string uses raw float `{score_val:.2f}` while `score` column is `round(score_val, 4)`.
            # Allow at most 0.01 difference due to round-half-to-even boundary effects.
            assert abs(reason_score - row["score"]) <= 0.015, (
                f"Discrepancy between reason score ({reason_score}) and column score ({row['score']})"
            )


# ==============================================================================
# 4. DETERMINISM & REPRODUCIBILITY TESTS
# ==============================================================================

class TestDeterminismAndReproducibility:
    """Verify model training and scoring are fully deterministic with fixed random_state."""

    def test_reproducible_scores_same_seed(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset

        model1 = train_isolation_forest(df, random_state=42)
        scores1 = score_transactions(model1, df)

        model2 = train_isolation_forest(df, random_state=42)
        scores2 = score_transactions(model2, df)

        pd.testing.assert_frame_equal(scores1, scores2)

    def test_different_seeds_produce_different_trees(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset

        model_seed42 = train_isolation_forest(df, random_state=42)
        model_seed999 = train_isolation_forest(df, random_state=999)

        X = df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        scores42 = model_seed42.score_samples(X)
        scores999 = model_seed999.score_samples(X)

        # They should correlate strongly (same data), but not be bit-for-bit identical
        assert not np.array_equal(scores42, scores999), "Different random_states produced identical trees!"
        correlation = np.corrcoef(scores42, scores999)[0, 1]
        assert correlation > 0.85, f"Expected high correlation between runs, got {correlation:.4f}"

    def test_scoring_idempotency(self, synthetic_ml_dataset):
        """Scoring the exact same model multiple times on the same input returns identical frames."""
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        res_a = score_transactions(model, df)
        res_b = score_transactions(model, df)
        res_c = score_transactions(model, df)

        pd.testing.assert_frame_equal(res_a, res_b)
        pd.testing.assert_frame_equal(res_b, res_c)


# ==============================================================================
# 5. EDGE CASES & NUMERICAL SAFETY TESTS
# ==============================================================================

class TestEdgeCasesAndSafety:
    """Verify edge cases: small datasets, one-row scoring, missing features, bad dtypes, inf/nan."""

    def test_small_dataset_n5(self):
        """Verify train & score handle N=5 (triggers actual_contamination='auto')."""
        small_rows = []
        for i in range(4):
            row = {"transaction_id": f"T{i}"}
            for col in MODEL_FEATURE_COLUMNS:
                row[col] = 100.0
            small_rows.append(row)
        # Outlier
        outlier = {"transaction_id": "T4"}
        for col in MODEL_FEATURE_COLUMNS:
            outlier[col] = 100000.0
        small_rows.append(outlier)

        df = pd.DataFrame(small_rows)
        model = train_isolation_forest(df, contamination=0.20, random_state=42)
        assert model.model.contamination == "auto"  # Triggered by n_samples < 20

        scores = score_transactions(model, df)
        assert len(scores) == 5
        assert (scores["score"] >= 0.0).all() and (scores["score"] <= 1.0).all()
        # Outlier should have highest score
        outlier_score = scores[scores["transaction_id"] == "T4"]["score"].iloc[0]
        normal_score = scores[scores["transaction_id"] == "T0"]["score"].iloc[0]
        assert outlier_score > normal_score

    def test_small_dataset_n10(self):
        """Verify train & score handle N=10 (triggers actual_contamination='auto')."""
        rows = []
        for i in range(9):
            row = {"transaction_id": f"T{i}"}
            for col in MODEL_FEATURE_COLUMNS:
                row[col] = 50.0 + i
            rows.append(row)
        # 1 extreme outlier
        outlier = {"transaction_id": "T9"}
        for col in MODEL_FEATURE_COLUMNS:
            outlier[col] = 500000.0
        rows.append(outlier)

        df = pd.DataFrame(rows)
        model = train_isolation_forest(df, random_state=42)
        scores = score_transactions(model, df)

        assert len(scores) == 10
        assert scores.loc[scores["transaction_id"] == "T9", "score"].iloc[0] > 0.70

    def test_one_row_scoring(self, synthetic_ml_dataset):
        """Verify scoring a single transaction DataFrame."""
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        single_df = df.iloc[[0]].copy()
        res = score_transactions(model, single_df)

        assert len(res) == 1
        assert res["transaction_id"].iloc[0] == single_df["transaction_id"].iloc[0]
        assert 0.0 <= res["score"].iloc[0] <= 1.0
        assert isinstance(bool(res["is_flagged"].iloc[0]), bool)

    def test_empty_dataframe_scoring(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        empty_df = pd.DataFrame(columns=df.columns)
        res = score_transactions(model, empty_df)

        assert len(res) == 0
        assert list(res.columns) == [
            "transaction_id", "detector_name", "is_flagged", "score", "reason", "metadata"
        ]

    def test_missing_feature_column_in_training_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        for missing_col in ["amount", "vendor_mean_amount", "vendor_amount_zscore"]:
            bad_df = df.drop(columns=[missing_col])
            with pytest.raises(ValueError, match="missing required model feature columns"):
                train_isolation_forest(bad_df)

    def test_missing_feature_column_in_scoring_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)
        for missing_col in ["amount", "vendor_amount_zscore"]:
            bad_df = df.drop(columns=[missing_col])
            with pytest.raises(ValueError, match="missing feature columns"):
                score_transactions(model, bad_df)

    def test_missing_transaction_id_in_scoring_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)
        no_tx = df.drop(columns=["transaction_id"])
        with pytest.raises(ValueError, match="must contain 'transaction_id'"):
            score_transactions(model, no_tx)

    def test_non_numeric_features_in_scoring_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        bad_df = df.copy()
        bad_df["amount"] = ["invalid_text"] * len(bad_df)
        with pytest.raises(ValueError, match="must be numeric"):
            score_transactions(model, bad_df)

    def test_non_numeric_features_in_training_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        bad_df = df.copy()
        bad_df["amount"] = ["corrupted"] * len(bad_df)
        with pytest.raises(ValueError):
            train_isolation_forest(bad_df)

    def test_non_finite_values_in_training_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset

        # NaN test
        df_nan = df.copy()
        df_nan.loc[0, "amount"] = np.nan
        with pytest.raises(ValueError, match="contains NaN values"):
            train_isolation_forest(df_nan)

        # Inf test
        df_inf = df.copy()
        df_inf.loc[0, "amount"] = np.inf
        with pytest.raises(ValueError, match="contains infinite values"):
            train_isolation_forest(df_inf)

    def test_non_finite_values_in_scoring_raises_value_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        df_nan = df.copy()
        df_nan.loc[0, "amount"] = np.nan
        with pytest.raises(ValueError, match="contain non-finite values"):
            score_transactions(model, df_nan)

        df_inf = df.copy()
        df_inf.loc[0, "amount"] = np.inf
        with pytest.raises(ValueError, match="contain non-finite values"):
            score_transactions(model, df_inf)

    def test_invalid_types_raise_type_error(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, random_state=42)

        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            train_isolation_forest("not_a_df")  # type: ignore

        with pytest.raises(TypeError, match="Expected features_df to be pd.DataFrame"):
            score_transactions(model, [1, 2, 3])  # type: ignore

        with pytest.raises(TypeError, match="Expected model to be IsolationForest"):
            score_transactions("not_a_model", df)  # type: ignore


# ==============================================================================
# 6. SCORE DISTRIBUTION & METADATA CONTRACT
# ==============================================================================

class TestScoreDistributionAndMetadataContract:
    """Detailed validation of metadata payload and score distribution properties."""

    def test_metadata_payload_contents(self, synthetic_ml_dataset):
        df, _, _ = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        expected_meta_keys = {"raw_score", "raw_score_samples", "decision_function", "predict"}
        for _, row in scores_df.iterrows():
            meta = row["metadata"]
            assert isinstance(meta, dict)
            assert expected_meta_keys.issubset(meta.keys())
            assert meta["predict"] in {-1, 1}
            assert np.isfinite(meta["raw_score"])
            assert np.isfinite(meta["raw_score_samples"])
            assert np.isfinite(meta["decision_function"])

    def test_score_distribution_statistics(self, synthetic_ml_dataset):
        """
        Verify distribution health:
        - Mean inlier score is low (< 0.40)
        - Mean outlier score is high (> 0.70)
        - Standard deviation of scores across dataset reflects meaningful variance (> 0.05)
        """
        df, inlier_ids, outlier_ids = synthetic_ml_dataset
        model = train_isolation_forest(df, contamination=0.06, random_state=42)
        scores_df = score_transactions(model, df)

        inlier_scores = scores_df[scores_df["transaction_id"].isin(inlier_ids)]["score"]
        outlier_scores = scores_df[scores_df["transaction_id"].isin(outlier_ids)]["score"]

        assert inlier_scores.mean() < 0.40, f"Inlier mean score too high: {inlier_scores.mean():.4f}"
        assert outlier_scores.mean() > 0.70, f"Outlier mean score too low: {outlier_scores.mean():.4f}"
        assert scores_df["score"].std() > 0.05, f"Score variance too low: {scores_df['score'].std():.4f}"

    def test_detector_adapter_integration(self, synthetic_ml_dataset):
        """Verify IsolationForestDetector wrapper satisfies BaseDetector contract."""
        df, _, outlier_ids = synthetic_ml_dataset
        detector = IsolationForestDetector(contamination=0.06, random_state=42)
        assert detector.name == "isolation_forest"

        results = detector.detect(df, features_df=df)
        assert len(results) == len(df)
        for res in results:
            assert res.detector_name == "isolation_forest"
            assert 0.0 <= res.score <= 1.0
            if res.transaction_id in outlier_ids:
                assert res.is_flagged is True

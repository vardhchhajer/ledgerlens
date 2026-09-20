"""
Function 16: train_isolation_forest
Function 17: score_transactions

Unsupervised anomaly detection using scikit-learn Isolation Forest on numerical features.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from backend.app.models.schemas import DetectionResult
from backend.app.detectors.base import BaseDetector
from backend.app.processing.feature_engineering import MODEL_FEATURE_COLUMNS


@dataclass
class IsolationForestWrapper:
    """
    Wrapper for a trained Isolation Forest model, retaining deterministic metadata,
    exact feature column names, and scoring calibration parameters.
    """
    model: IsolationForest
    feature_names: List[str]
    random_state: int = 42
    contamination: float = 0.05
    n_samples_train_: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_feature_names(self) -> List[str]:
        """Return the exact sequence of feature column names used during training."""
        return list(self.feature_names)

    def score_samples(self, X: Any) -> np.ndarray:
        """Forward to underlying IsolationForest.score_samples."""
        return self.model.score_samples(X)

    def decision_function(self, X: Any) -> np.ndarray:
        """Forward to underlying IsolationForest.decision_function."""
        return self.model.decision_function(X)

    def predict(self, X: Any) -> np.ndarray:
        """Forward to underlying IsolationForest.predict."""
        return self.model.predict(X)


# Contract alias
IsolationForestModel = IsolationForestWrapper


def train_isolation_forest(
    features_df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
    n_estimators: int = 100,
) -> IsolationForestWrapper:
    """
    Train an unsupervised Isolation Forest model using numerical feature columns.

    Excludes 'transaction_id' and any non-feature metadata columns.
    Enforces deterministic reproducibility, numerical safety (no NaNs, Infs),
    and retains complete metadata for downstream scoring and SHAP explainability.

    Parameters
    ----------
    features_df : pd.DataFrame
        DataFrame containing at least the 17 MODEL_FEATURE_COLUMNS.
    contamination : float, default=0.05
        Expected proportion of outliers in the dataset.
    random_state : int, default=42
        Explicit random state for deterministic training.
    n_estimators : int, default=100
        Number of isolation trees in the ensemble.

    Returns
    -------
    IsolationForestWrapper
        Wrapper holding the fitted model and feature column registry.

    Raises
    ------
    TypeError
        If features_df is not a pandas DataFrame.
    ValueError
        If features_df is empty, missing required columns, or contains NaN/Inf values.
    """
    if not isinstance(features_df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(features_df).__name__}")

    if features_df.empty:
        raise ValueError("Cannot train IsolationForest on an empty DataFrame.")

    # Validate presence of all required model features
    missing_cols = [c for c in MODEL_FEATURE_COLUMNS if c not in features_df.columns]
    if missing_cols:
        raise ValueError(f"features_df is missing required model feature columns: {missing_cols}")

    # Extract strictly the model features in canonical order
    X_df = features_df[MODEL_FEATURE_COLUMNS]

    # Verify numerical safety: no NaN, Inf, -Inf
    if X_df.isna().any().any():
        raise ValueError("features_df contains NaN values in model feature columns.")

    X_vals = X_df.to_numpy(dtype=np.float64)
    if not np.isfinite(X_vals).all():
        raise ValueError("features_df contains infinite values in model feature columns.")

    n_samples = len(X_vals)

    # Scikit-learn requires contamination to be in (0, 0.5] or 'auto'
    actual_contamination: Union[str, float] = contamination
    if n_samples < 20 or contamination <= 0.0 or contamination > 0.5:
        actual_contamination = "auto"

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=actual_contamination,
        random_state=random_state,
    )
    model.fit(X_vals)

    return IsolationForestWrapper(
        model=model,
        feature_names=list(MODEL_FEATURE_COLUMNS),
        random_state=random_state,
        contamination=float(contamination) if isinstance(contamination, (int, float)) else 0.05,
        n_samples_train_=n_samples,
        metadata={"n_estimators": n_estimators},
    )


def score_transactions(
    model: Union[IsolationForestWrapper, IsolationForest],
    features_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply a trained Isolation Forest model to feature rows and return standardized anomaly scores.

    Output format guarantees:
    - Normalization: Scores are strictly bounded in [0.0, 1.0].
    - Semantics: 1.0 = most anomalous, 0.0 = least anomalous.
    - Flagging: is_flagged is True for detected outliers (predict == -1 or score >= 0.60).
    - Alignment: Row ordering and transaction_id correspond 1:1 with features_df.
    - Zero mutation of input DataFrame.
    """
    if not isinstance(model, (IsolationForestWrapper, IsolationForest)):
        raise TypeError(
            f"Expected model to be IsolationForest or IsolationForestWrapper, got {type(model).__name__}"
        )

    if isinstance(model, IsolationForest):
        if not hasattr(model, "estimators_") or model.estimators_ is None:
            raise ValueError("Model is not fitted. Call fit() before scoring.")
        feature_names = MODEL_FEATURE_COLUMNS
        raw_model = model
    else:
        feature_names = model.feature_names
        raw_model = model.model

    if not isinstance(features_df, pd.DataFrame):
        raise TypeError(f"Expected features_df to be pd.DataFrame, got {type(features_df).__name__}")

    expected_cols = ["transaction_id", "detector_name", "is_flagged", "score", "reason", "metadata"]

    if features_df.empty:
        empty_df = pd.DataFrame(columns=expected_cols)
        empty_df["is_flagged"] = empty_df["is_flagged"].astype(bool)
        empty_df["score"] = empty_df["score"].astype(np.float64)
        return empty_df

    if "transaction_id" not in features_df.columns:
        raise ValueError("features_df must contain 'transaction_id' column.")

    missing_features = [c for c in feature_names if c not in features_df.columns]
    if missing_features:
        raise ValueError(f"features_df is missing feature columns: {missing_features}")

    for c in feature_names:
        if not pd.api.types.is_numeric_dtype(features_df[c]):
            raise ValueError(f"Feature column '{c}' must be numeric, got {features_df[c].dtype}")

    X_df = features_df[feature_names]

    if X_df.isna().any().any():
        raise ValueError("features_df columns contain non-finite values (NaNs found).")

    X_vals = X_df.to_numpy(dtype=np.float64)
    if not np.isfinite(X_vals).all():
        raise ValueError("features_df columns contain non-finite values (inf found).")

    decision_scores = raw_model.decision_function(X_vals)
    raw_score_samples = raw_model.score_samples(X_vals)
    predictions = raw_model.predict(X_vals)

    calibrated_scores = 1.0 / (1.0 + np.exp(decision_scores * 10.0))
    calibrated_scores = np.clip(calibrated_scores, 0.0, 1.0)

    results: List[Dict[str, Any]] = []
    for i, tx_id in enumerate(features_df["transaction_id"]):
        score_val = float(calibrated_scores[i])
        is_flagged = bool(predictions[i] == -1 or score_val >= 0.60)

        if is_flagged:
            reason = f"Statistical outlier: Isolation Forest identified unusual feature combination (score: {score_val:.2f})"
        else:
            reason = f"Normal transaction pattern (score: {score_val:.2f})"

        raw_sample = float(raw_score_samples[i])
        dec_val = float(decision_scores[i])

        results.append({
            "transaction_id": str(tx_id),
            "detector_name": "isolation_forest",
            "is_flagged": is_flagged,
            "score": round(score_val, 4),
            "reason": reason,
            "metadata": {
                "raw_score": round(raw_sample, 4),
                "raw_score_samples": round(raw_sample, 4),
                "decision_function": round(dec_val, 4),
                "predict": int(predictions[i]),
            },
        })

    res_df = pd.DataFrame(results)
    res_df["score"] = res_df["score"].astype(np.float64)
    res_df["is_flagged"] = res_df["is_flagged"].astype(bool)
    return res_df


class IsolationForestDetector(BaseDetector):
    """BaseDetector adapter for Isolation Forest Anomaly Detection."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42, **kwargs):
        self.contamination = contamination
        self.random_state = random_state
        self._model: Optional[IsolationForestWrapper] = None

    @property
    def name(self) -> str:
        return "isolation_forest"

    def detect(self, df: pd.DataFrame, features_df: Optional[pd.DataFrame] = None, **kwargs) -> List[DetectionResult]:
        """Run Isolation Forest detection on transaction DataFrame."""
        if features_df is None:
            from backend.app.processing.feature_engineering import engineer_features
            features_df = engineer_features(df)

        self._model = train_isolation_forest(
            features_df,
            contamination=self.contamination,
            random_state=self.random_state,
        )

        score_df = score_transactions(self._model, features_df)
        results: List[DetectionResult] = []
        for _, row in score_df.iterrows():
            results.append(DetectionResult(
                transaction_id=str(row["transaction_id"]),
                detector_name=self.name,
                is_flagged=bool(row["is_flagged"]),
                score=float(row["score"]),
                reason=str(row["reason"]),
                metadata=dict(row.get("metadata") or {}),
            ))
        return results


IsolationForestModel = IsolationForestWrapper

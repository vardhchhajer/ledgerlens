# AI-Powered Financial Audit Anomaly Detection Platform
# Canonical Architectural & Implementation Contracts (Functions 16–31)

Version: 1.0.0 (Frozen)
Date: 2026-09-03
Lead Engineering Orchestrator: Michael (god)

---

## 1. System Overview & Invariant Principles

1. **Non-Regression Invariant**: Functions 1–15 are stable and immutable unless an integration bug is proven. Baseline is 244 passing tests.
2. **Deterministic Processing**: All random states are explicit (`random_state=42`). Feature column ordering is strictly immutable.
3. **No Fabrication**: Financial figures, dates, and IDs are strictly preserved from source data.
4. **Non-Accusatory Audit Language**: The platform identifies "statistical anomalies" and "unusual patterns", never "fraud" or "fraudulent".
5. **Unified Anomaly Score Semantics**:
   - Range: `[0.0, 1.0]` for all detector scores and composite risk scores.
   - Direction: `1.0` = most anomalous / highest risk; `0.0` = normal / lowest risk.
   - Risk Tiers:
     - `HIGH`: composite_score >= 0.70
     - `MEDIUM`: 0.40 <= composite_score < 0.70
     - `LOW`: composite_score < 0.40

---

## 2. Canonical Data Models & Schemas

### 2.1 DetectionResult
```python
class DetectionResult(BaseModel):
    transaction_id: str
    detector_name: str
    is_flagged: bool
    score: float  # [0.0, 1.0] where 1.0 is most anomalous
    reason: str
    metadata: dict = {}
```

### 2.2 RiskScore
```python
class RiskScore(BaseModel):
    transaction_id: str
    composite_score: float  # [0.0, 1.0]
    risk_tier: str          # 'LOW' | 'MEDIUM' | 'HIGH'
    contributing_detectors: list[str]
    top_reason: str
```

### 2.3 API Schemas

```python
class TransactionSchema(BaseModel):
    transaction_id: str
    entry_date: str
    account_head: str
    counterparty_name: str
    amount: float
    debit_credit: str
    reference_no: Optional[str] = None
    description: Optional[str] = None

class UploadResponse(BaseModel):
    session_id: str
    source_format: str
    row_count: int
    ingestion_summary: dict
    status: str

class AnalysisRequest(BaseModel):
    session_id: str

class AnalysisResult(BaseModel):
    session_id: str
    total_transactions: int
    flagged_transactions: int
    summary: dict
    results: list[dict]

class RiskScoreSchema(BaseModel):
    transaction_id: str
    composite_score: float
    risk_tier: str
    contributing_detectors: list[str]
    top_reason: str
```

---

## 3. Function-by-Function Contracts (16–31)

### Function 16: `train_isolation_forest(features_df)`
- **Module**: `backend.app.detectors.isolation_forest`
- **Input**: `features_df: pd.DataFrame` containing `MODEL_FEATURE_COLUMNS` and `transaction_id`.
- **Output**: Trained `IsolationForestWrapper` instance (retains fitted `IsolationForest`, `feature_names: list[str]`, `random_state: int`).
- **Exceptions**:
  - `TypeError` if input is not DataFrame.
  - `ValueError` if required model feature columns are missing or if DataFrame is empty.
- **Dependencies**: `sklearn.ensemble.IsolationForest`, `MODEL_FEATURE_COLUMNS`.
- **Side Effects**: None (pure model training, no file/global mutations).
- **Required Fields**: All 17 `MODEL_FEATURE_COLUMNS`. Excludes `transaction_id` from model training vector.
- **Determinism**: Strict `random_state=42`.
- **Test Requirements**: Normal dataset, small dataset (e.g. 2-5 rows), empty data, constant features, missing/inf values validation, metadata exclusion.

### Function 17: `score_transactions(model, features_df)`
- **Module**: `backend.app.detectors.isolation_forest`
- **Input**: `model: IsolationForestWrapper`, `features_df: pd.DataFrame`.
- **Output**: `pd.DataFrame` with columns `["transaction_id", "detector_name", "is_flagged", "score", "reason", "metadata"]`.
- **Exceptions**:
  - `TypeError` if model or features_df invalid.
  - `ValueError` if features_df is empty or missing required feature columns.
- **Score Semantics**:
  - Uses `model.score_samples(X)`.
  - Normalizes raw scores into `[0.0, 1.0]` where 1.0 is most anomalous.
  - `is_flagged` is `True` if `predict == -1` or `score >= 0.60`.
- **Determinism**: Perfectly reproducible given identical model and data.
- **Test Requirements**: Score range `[0.0, 1.0]`, score direction (outliers score higher), row count preservation, transaction_id alignment.

### Function 18: `explain_with_shap(model, features_df, transaction_id)`
- **Module**: `backend.app.scoring.explainer`
- **Input**: `model: IsolationForestWrapper`, `features_df: pd.DataFrame`, `transaction_id: str`.
- **Output**: `dict`:
  - `transaction_id: str`
  - `base_value: float`
  - `features: list[dict]` (sorted descending by anomaly contribution: `feature_name`, `feature_value`, `shap_value`, `anomaly_contribution`)
- **Exceptions**:
  - `KeyError` if `transaction_id` not found in `features_df`.
  - `ValueError` if features_df empty or missing columns.
- **Semantics**: In tree-based Isolation Forest, lower path length means more anomalous. Raw SHAP negative deviation indicates shorter path length, so `anomaly_contribution = -shap_value`.
- **Test Requirements**: Aligned feature values, correct sorting, non-existent ID handling, determinism.

### Function 19: `generate_ml_explanation(shap_values, transaction)`
- **Module**: `backend.app.scoring.explainer`
- **Input**: `shap_values: dict` (output of Function 18), `transaction: dict | pd.Series`.
- **Output**: `str` — CA-readable, evidence-based, non-accusatory summary.
- **Exceptions**: Gracefully handles missing transaction metadata or empty features with a safe default explanation.
- **Vocabulary Guardrails**: Never use the word "fraud" or "fraudulent". Use phrases like "The model flagged this transaction as unusual because..."
- **Test Requirements**: Top feature attribution, multi-feature explanation, edge cases, vocabulary checks.

### Function 20: `create_app()`
- **Module**: `backend.app.main`
- **Input**: None.
- **Output**: `fastapi.FastAPI` application instance.
- **Configuration**: CORS middleware, routers registered (`/api/upload`, `/api/analysis`, `/api/transactions`), `/health` endpoint.
- **Test Requirements**: App creation, OpenAPI spec accessible, health check returns `{"status": "healthy"}`.

### Functions 21–25: Storage & Session Management
- **Module**: `backend.app.storage.session_store`
- **Contracts**:
  - `create_session() -> str`: Generates a URL-safe UUID string.
  - `save_dataframe(session_id: str, df: pd.DataFrame) -> None`: Stores defensive deep copy.
  - `load_dataframe(session_id: str) -> pd.DataFrame`: Returns defensive deep copy. Raises `KeyError` if not found.
  - `save_results(session_id: str, results_df: pd.DataFrame) -> None`: Stores defensive deep copy.
  - `load_results(session_id: str) -> pd.DataFrame`: Returns defensive deep copy. Raises `KeyError` if not found.
  - Status management: `set_status(session_id: str, status: str)`, `get_status(session_id: str) -> str`.
- **Safety**: Thread-safe with `threading.Lock`.
- **Test Requirements**: Isolation between sessions, deep copy immutability, missing session error.

### Function 26: `run_analysis(session_id)`
- **Module**: `backend.app.processing.analysis_orchestrator`
- **Input**: `session_id: str`.
- **Output**: `AnalysisResult` (Pydantic model / dict).
- **Execution Pipeline**:
  1. `df = load_dataframe(session_id)`
  2. `features_df = engineer_features(df)`
  3. `model = train_isolation_forest(features_df)`
  4. `if_results = score_transactions(model, features_df)`
  5. Run Duplicate Detector -> `dup_results`
  6. Run Benford Detector -> `benford_results`
  7. Compute composite risk via `RiskEngine`
  8. For flagged transactions, compute SHAP + ML explanation
  9. Merge into unified audit results DataFrame and call `save_results(session_id, results_df)`
  10. Return `AnalysisResult`
- **Test Requirements**: End-to-end integration, transaction alignment, metric consistency.

### Function 27: `upload_file(file)`
- **Module**: `backend.app.routers.upload`
- **Input**: `file: fastapi.UploadFile`.
- **Output**: `UploadResponse`.
- **Pipeline**: Ingest via Functions 1–12, create session, save DataFrame, set status to `ready`.
- **HTTP**: `201 Created` on success, `400/422` on invalid/unsupported format.

### Function 28: `get_upload_status(session_id)`
- **Module**: `backend.app.routers.upload`
- **Input**: `session_id: str`.
- **Output**: `dict` (e.g. `{"session_id": str, "status": str, "row_count": int}`).
- **HTTP**: `200 OK` on success, `404 Not Found` for invalid session.

### Function 29: `get_results(session_id, filters)`
- **Module**: `backend.app.routers.analysis`
- **Input**: `session_id: str`, query params: `risk_tier: Optional[str]`, `detector: Optional[str]`, `account_head: Optional[str]`, `limit: int`, `offset: int`.
- **Output**: `dict` containing list of filtered transaction results.
- **HTTP**: `200 OK`, `404 Not Found` if session or results not found.

### Function 30: `get_summary_stats(session_id)`
- **Module**: `backend.app.routers.analysis`
- **Input**: `session_id: str`.
- **Output**: `dict` with:
  - `total_transactions: int`
  - `flagged_transactions: int`
  - `high_risk_count: int`
  - `medium_risk_count: int`
  - `low_risk_count: int`
  - `detector_counts: dict[str, int]`
  - `total_flagged_amount: float`
- **Consistency**: `high_risk_count + medium_risk_count + low_risk_count == total_transactions`.

### Function 31: `get_transaction_detail(session_id, transaction_id)`
- **Module**: `backend.app.routers.transactions`
- **Input**: `session_id: str`, `transaction_id: str`.
- **Output**: Comprehensive audit drill-down:
  - `transaction`: transaction fields
  - `detections`: list of `DetectionResult` records
  - `risk`: `RiskScore`
  - `ml_explanation`: evidence-based explanation
- **HTTP**: `200 OK`, `404 Not Found` if session or transaction_id missing.

---

## 4. Quality Gates

- **Gate 1: Contract Gate** (Complete)
- **Gate 2: Unit Gate** (Every function has focused unit test suite)
- **Gate 3: Integration Gate** (Pipeline cross-module integration tests)
- **Gate 4: Full Regression Gate** (All 244 original tests pass + all new tests pass)
- **Gate 5: End-to-End Gate** (Synthetic & real file ingestion through API drill-down)

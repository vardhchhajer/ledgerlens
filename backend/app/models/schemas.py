"""
Canonical Pydantic models and API schemas for Financial Audit Anomaly Detection Platform.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DetectionResult(BaseModel):
    """Result from an individual anomaly detector for a specific transaction."""
    transaction_id: str
    detector_name: str
    is_flagged: bool
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized anomaly score in [0.0, 1.0]")
    reason: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RiskScore(BaseModel):
    """Aggregated risk score synthesized across all detectors."""
    transaction_id: str
    composite_score: float = Field(..., ge=0.0, le=1.0, description="Composite risk score in [0.0, 1.0]")
    risk_tier: str = Field(..., description="'LOW', 'MEDIUM', or 'HIGH'")
    contributing_detectors: List[str] = Field(default_factory=list)
    top_reason: str


# Alias for explicit naming requirement in Section 4
RiskScoreSchema = RiskScore


class TransactionSchema(BaseModel):
    """Canonical representation of a single audit transaction."""
    transaction_id: str
    entry_date: str
    account_head: str
    counterparty_name: str
    amount: float
    debit_credit: str
    reference_no: Optional[str] = None
    description: Optional[str] = None


class UploadResponse(BaseModel):
    """Response returned after successful file ingestion and session creation."""
    session_id: str
    source_format: str
    row_count: int
    ingestion_summary: Dict[str, Any] = Field(default_factory=dict)
    status: str = "ready"


class AnalysisRequest(BaseModel):
    """Request payload to initiate analysis on an uploaded session."""
    session_id: str


class AnalysisResult(BaseModel):
    """Summary and high-level results of an executed analysis."""
    session_id: str
    total_transactions: int
    flagged_transactions: int
    summary: Dict[str, Any] = Field(default_factory=dict)
    results: List[Dict[str, Any]] = Field(default_factory=list)


class TransactionDetailResponse(BaseModel):
    """Deep-dive drill-down view of a single transaction for audit verification."""
    transaction: Dict[str, Any]
    detections: List[DetectionResult] = Field(default_factory=list)
    supplemental_detections: List[DetectionResult] = Field(default_factory=list)
    risk: RiskScore
    ml_explanation: Optional[str] = None


class InvestigationStatusUpdate(BaseModel):
    """A reviewer-owned state change for one transaction investigation."""
    review_status: str = Field(..., pattern="^(OPEN|UNDER_REVIEW|RESOLVED|DISMISSED|REOPENED)$")
    reviewer: Optional[str] = Field(None, max_length=200)


class InvestigationNoteCreate(BaseModel):
    """An append-only investigation note."""
    text: str = Field(..., min_length=1, max_length=4000)
    author: Optional[str] = Field(None, max_length=200)


class QueryValidationRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=20000)


class MappingSuggestionRequest(BaseModel):
    columns: List[str] = Field(..., min_length=1, max_length=300)


class QueryTemplateRequest(BaseModel):
    table_name: str = Field(..., min_length=1, max_length=300)
    mapping: Dict[str, str] = Field(..., min_length=1)
    limit: int = Field(10000, ge=1, le=100000)


class AuthStartRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    name: Optional[str] = Field(None, max_length=200)


class AuthVerifyRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    code: str = Field(..., min_length=6, max_length=6)


class EnvironmentCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)

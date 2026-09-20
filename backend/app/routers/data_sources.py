"""ERP-agnostic export preparation endpoints. No database connection is provided."""

from fastapi import APIRouter, HTTPException, status

from backend.app.integration.erp_bridge import generate_query_template, prepare_export_query, suggest_column_mappings, validate_read_only_sql
from backend.app.models.schemas import MappingSuggestionRequest, QueryTemplateRequest, QueryValidationRequest


router = APIRouter()


@router.post("/data-sources/query/validate")
async def validate_query(payload: QueryValidationRequest):
    return validate_read_only_sql(payload.query)


@router.post("/data-sources/query/prepare")
async def prepare_query(payload: QueryValidationRequest):
    """Analyze a reviewed SELECT and produce a canonical export query without running it."""
    return prepare_export_query(payload.query)


@router.post("/data-sources/mapping/suggest")
async def suggest_mappings(payload: MappingSuggestionRequest):
    return {
        "suggestions": suggest_column_mappings(payload.columns),
        "note": "Suggestions require reviewer confirmation before an export is used for analysis.",
    }


@router.post("/data-sources/query/template")
async def query_template(payload: QueryTemplateRequest):
    try:
        return generate_query_template(payload.table_name, payload.mapping, payload.limit)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

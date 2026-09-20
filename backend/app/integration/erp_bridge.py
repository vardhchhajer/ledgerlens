"""Read-only query and mapping preparation. This module never connects to a database."""

from __future__ import annotations

import re
from typing import Any

from backend.app.ingestion.loaders import CANONICAL_ALIASES, REQUIRED_CANONICAL_COLUMNS


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_UNSAFE_SQL = re.compile(
    r"\b(?:insert|update|delete|drop|alter|truncate|create|grant|revoke|merge|exec(?:ute)?|call|copy|attach|pragma|vacuum)\b",
    re.IGNORECASE,
)
_COMMENTS = re.compile(r"(?:--[^\r\n]*|/\*.*?\*/)", re.DOTALL)
_SIMPLE_SELECT = re.compile(r"^select\s+(?P<fields>.+?)\s+from\s+", re.IGNORECASE | re.DOTALL)
_OUTPUT_ALIAS = re.compile(r"(?:\s+as\s+|\s+)([A-Za-z_][A-Za-z0-9_]*)$", re.IGNORECASE)


def normalise_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def validate_read_only_sql(query: str) -> dict[str, Any]:
    """Perform conservative static validation; callers must still use read-only DB credentials."""
    cleaned = _COMMENTS.sub(" ", query or "").strip()
    violations: list[str] = []
    if not cleaned:
        violations.append("A query is required.")
    if ";" in cleaned:
        violations.append("Only one statement is allowed; semicolons are not accepted.")
    if cleaned and not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        violations.append("Only SELECT queries or SELECT CTEs are allowed.")
    unsafe_match = _UNSAFE_SQL.search(cleaned)
    if unsafe_match:
        violations.append(f"Disallowed SQL operation: {unsafe_match.group(0).upper()}.")
    return {
        "read_only": not violations,
        "violations": violations,
        "normalised_query": cleaned if not violations else None,
        "note": "Static validation only. This platform does not execute this query or store database credentials.",
    }


def suggest_column_mappings(columns: list[str]) -> list[dict[str, Any]]:
    """Offer transparent alias-based mapping suggestions; never silently apply a mapping."""
    cleaned_columns = [str(column).strip() for column in columns if str(column).strip()]
    normalized = {column: normalise_header(column) for column in cleaned_columns}
    suggestions: list[dict[str, Any]] = []
    for canonical, aliases in CANONICAL_ALIASES.items():
        candidates = [column for column, value in normalized.items() if value in {normalise_header(alias) for alias in aliases}]
        suggestions.append({
            "canonical_field": canonical,
            "required": canonical in REQUIRED_CANONICAL_COLUMNS,
            "candidates": candidates,
            "suggested_source_column": candidates[0] if len(candidates) == 1 else None,
            "confidence": "high" if len(candidates) == 1 else ("ambiguous" if len(candidates) > 1 else "none"),
        })
    return suggestions


def generate_query_template(table_name: str, mapping: dict[str, str], limit: int = 10000) -> dict[str, Any]:
    """Build a safe-export template from reviewed source identifiers, without execution."""
    if not _IDENTIFIER.fullmatch(table_name or ""):
        raise ValueError("Table name must contain only letters, numbers, underscores, and dot-separated schema names.")
    if not mapping:
        raise ValueError("At least one reviewed column mapping is required.")
    missing = sorted(set(REQUIRED_CANONICAL_COLUMNS).difference(mapping))
    if missing:
        raise ValueError(f"Required mappings are missing: {', '.join(missing)}")
    invalid_sources = [source for source in mapping.values() if not _IDENTIFIER.fullmatch(source or "")]
    if invalid_sources:
        raise ValueError("Source columns must be simple identifiers; quote or transform them in your ERP export first.")
    safe_limit = min(max(int(limit), 1), 100000)
    select_list = ",\n  ".join(f"{source} AS {canonical}" for canonical, source in mapping.items())
    return {
        "query_template": f"SELECT\n  {select_list}\nFROM {table_name}\nLIMIT {safe_limit}",
        "limit": safe_limit,
        "note": "Review this template in your ERP or database tool and export the result. It is not executed by this platform.",
    }


def _split_select_fields(fields: str) -> list[str]:
    """Split a simple SELECT list while preserving commas inside function calls."""
    items, current, depth = [], [], 0
    for character in fields:
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        if character == "," and depth == 0:
            value = "".join(current).strip()
            if value:
                items.append(value)
            current = []
        else:
            current.append(character)
    value = "".join(current).strip()
    if value:
        items.append(value)
    return items


def extract_query_output_columns(query: str) -> list[str]:
    """Extract explicit output aliases from a simple SELECT for reviewer confirmation."""
    match = _SIMPLE_SELECT.match(query.strip())
    if not match:
        raise ValueError("Use a simple SELECT with explicit output columns before FROM; CTEs and SELECT * cannot be prepared automatically.")
    fields = _split_select_fields(match.group("fields"))
    if not fields or any(field.strip() == "*" or field.strip().endswith(".*") for field in fields):
        raise ValueError("Replace SELECT * with explicit, simple aliases so the export mapping can be reviewed.")
    columns: list[str] = []
    for field in fields:
        alias = _OUTPUT_ALIAS.search(field)
        if alias:
            columns.append(alias.group(1))
            continue
        identifier = field.strip().split(".")[-1]
        if _IDENTIFIER.fullmatch(identifier):
            columns.append(identifier)
            continue
        raise ValueError(f"Give expression '{field}' a simple AS alias before preparing the export.")
    return columns


def prepare_export_query(query: str) -> dict[str, Any]:
    """Create a canonical, run-in-your-ERP export query from a reviewed SELECT query."""
    validation = validate_read_only_sql(query)
    if not validation["read_only"]:
        return {**validation, "output_columns": [], "suggestions": [], "export_query": None}

    normalized_query = str(validation["normalised_query"])
    try:
        output_columns = extract_query_output_columns(normalized_query)
    except ValueError as exc:
        return {
            **validation,
            "read_only": False,
            "violations": [str(exc)],
            "output_columns": [],
            "suggestions": [],
            "export_query": None,
        }

    suggestions = suggest_column_mappings(output_columns)
    mapping = {
        item["canonical_field"]: str(item["suggested_source_column"])
        for item in suggestions
        if item["suggested_source_column"] is not None
    }
    missing = sorted(set(REQUIRED_CANONICAL_COLUMNS).difference(mapping))
    if missing:
        return {
            **validation,
            "read_only": False,
            "violations": [f"Could not confidently map required fields: {', '.join(missing)}. Alias them in the ERP query and try again."],
            "output_columns": output_columns,
            "suggestions": suggestions,
            "export_query": None,
        }

    select_list = ",\n  ".join(f"audit_source.{source} AS {canonical}" for canonical, source in mapping.items())
    export_query = f"WITH audit_source AS (\n{normalized_query}\n)\nSELECT\n  {select_list}\nFROM audit_source"
    return {
        **validation,
        "output_columns": output_columns,
        "suggestions": suggestions,
        "export_query": export_query,
        "note": "Run this generated read-only query in your approved ERP/database tool, export the result as CSV, then paste that CSV below. LedgerLens never executes it.",
    }

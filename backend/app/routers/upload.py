"""Upload and Ingestion Router.

Implements:
- Function 27: upload_file
- Function 28: get_upload_status
"""

import os
import json
import shutil
import tempfile
import logging
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from backend.app.ingestion.loaders import (
    detect_source_format,
    apply_reviewed_column_mapping,
    generate_ingestion_report,
    handle_missing_values,
    load_csv,
    load_delimited,
    load_excel,
    load_json_records,
    map_columns_to_schema,
    normalize_account_names,
    parse_tally_xml,
    remove_exact_duplicates,
    standardize_amounts,
    standardize_dates,
    validate_schema,
)
from backend.app.models.schemas import UploadResponse
from backend.app.storage.session_store import (
    create_session,
    assert_session_access,
    get_session_status,
    save_dataframe,
    set_session_status,
    update_session_metadata,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_file(request: Request, file: UploadFile = File(...), environment_id: str | None = Form(None), column_mapping: str | None = Form(None)):
    """Upload, inspect, parse, normalize, clean, and persist transaction audit ledger."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    suffix = os.path.splitext(file.filename)[1].lower()
    allowed_extensions = [".csv", ".tsv", ".txt", ".json", ".xlsx", ".xls", ".xml"]
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix}'. Allowed: {allowed_extensions}",
        )

    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = tmp.name
        shutil.copyfileobj(file.file, tmp)

    try:
        # 1. Source format detection
        source_format = detect_source_format(temp_path)

        # 2. Appropriate loader
        if source_format == "csv":
            raw_df = load_csv(temp_path)
        elif source_format == "delimited":
            raw_df = load_delimited(temp_path)
        elif source_format == "json":
            raw_df = load_json_records(temp_path)
        elif source_format == "excel":
            raw_df = load_excel(temp_path)
        elif source_format == "tally_xml":
            raw_df = parse_tally_xml(temp_path)
        else:
            raise ValueError(f"Unknown format '{source_format}'")

        if raw_df.empty:
            raise ValueError("Uploaded file contains no transaction data.")

        # 3. Canonicalization pipeline (Functions 5–12)
        reviewed_mapping_applied = False
        if column_mapping:
            try:
                reviewed_mapping = json.loads(column_mapping)
            except json.JSONDecodeError as exc:
                raise ValueError("Reviewed column mapping must be valid JSON.") from exc
            raw_df = apply_reviewed_column_mapping(raw_df, reviewed_mapping)
            reviewed_mapping_applied = True
        mapped_df = map_columns_to_schema(
            raw_df,
            source_format,
            reviewed_mapping_applied=reviewed_mapping_applied,
        )
        dated_df = standardize_dates(mapped_df)
        amount_df = standardize_amounts(dated_df)
        norm_df = normalize_account_names(amount_df)
        is_valid, errors = validate_schema(norm_df)
        if not is_valid:
            raise ValueError(f"Schema validation failed: {'; '.join(errors)}")
        ingestion_summary = generate_ingestion_report(norm_df)
        cleaned_df = handle_missing_values(norm_df)
        dedup_df = remove_exact_duplicates(cleaned_df)

        if dedup_df.empty:
            raise ValueError("All records were discarded due to missing required audit fields.")

        # Split Tally vouchers legitimately contain several ledger legs with
        # one voucher number.  Preserve the source ID while making the public
        # transaction key unique and drill-down safe.
        if "transaction_id" in dedup_df.columns:
            source_ids = dedup_df["transaction_id"].astype(str)
            occurrence = source_ids.groupby(source_ids).cumcount()
            if occurrence.gt(0).any():
                dedup_df["source_transaction_id"] = source_ids
                dedup_df["transaction_id"] = [
                    value if count == 0 else f"{value}__LINE_{count + 1}"
                    for value, count in zip(source_ids, occurrence)
                ]

        # 4. Storage & Session creation (Functions 21 & 22)
        owner = getattr(request.state, "current_user", None)
        owner_email = owner.get("email") if owner else None
        upload_metadata = {
            "source_filename": os.path.basename(file.filename),
            "source_format": source_format,
            "rows_received": int(len(norm_df)),
            "ingestion_summary": ingestion_summary,
            "environment_name": os.path.splitext(os.path.basename(file.filename))[0],
        }
        if environment_id:
            session_id = environment_id.strip()
            try:
                assert_session_access(session_id, owner_email)
                update_session_metadata(session_id, {key: value for key, value in upload_metadata.items() if key != "environment_name"})
            except KeyError:
                # A stale browser tab can retain an environment from another
                # session. Never block a legitimate new upload; start a fresh
                # environment when the referenced one no longer exists.
                session_id = create_session(upload_metadata, owner_email=owner_email)
        else:
            session_id = create_session(upload_metadata, owner_email=owner_email)
        save_dataframe(session_id, dedup_df)
        set_session_status(session_id, "ready")
        logger.info(
            "upload_processed session=%s source_format=%s accepted_rows=%s",
            session_id,
            source_format,
            len(dedup_df),
        )

        return UploadResponse(
            session_id=session_id,
            source_format=source_format,
            row_count=len(dedup_df),
            ingestion_summary=ingestion_summary,
            status="ready",
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File processing error: {str(exc)}",
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@router.get("/status/{session_id}")
@router.get("/upload/status/{session_id}", include_in_schema=False)
async def get_upload_status(session_id: str):
    """Retrieve current processing status for an upload session."""
    sid = session_id.strip()
    try:
        current_status = get_session_status(sid)
        return {
            "session_id": sid,
            "status": current_status,
        }
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{sid}' not found.",
        )

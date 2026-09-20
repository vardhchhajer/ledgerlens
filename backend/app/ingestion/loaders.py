import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd


def load_csv(filepath: str | Path) -> pd.DataFrame:
    """
    Read a CSV file from the supplied path and return its raw contents as a DataFrame.

    Preserves source columns, rows, data types, and formatting without modification.

    Parameters
    ----------
    filepath : str | Path
        Filesystem path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw tabular representation of the CSV contents.

    Raises
    ------
    FileNotFoundError
        If the file does not exist or is not a regular file.
    ValueError
        If the CSV file is completely empty (0 bytes).
    pd.errors.ParserError
        If the CSV structure is corrupted or cannot be parsed.
    """
    path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    # Use 'utf-8-sig' to automatically strip UTF-8 BOM headers common in Excel/export tools.
    # Fall back to 'latin1' if decoding fails on legacy single-byte encodings.
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")
    except pd.errors.EmptyDataError:
        raise ValueError(f"CSV file contains no data: {filepath}")


def load_delimited(filepath: str | Path) -> pd.DataFrame:
    """Read a TSV or text export, selecting tab separation when present."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Delimited file not found: {filepath}")
    try:
        sample = path.read_text(encoding="utf-8-sig", errors="replace")[:4096]
        separator = "\t" if "\t" in sample else None
        return pd.read_csv(path, encoding="utf-8-sig", sep=separator, engine="python")
    except pd.errors.EmptyDataError:
        raise ValueError(f"Delimited file contains no data: {filepath}")
    except Exception as exc:
        raise ValueError(f"Invalid delimited text export: {filepath}") from exc


def load_json_records(filepath: str | Path) -> pd.DataFrame:
    """Read a JSON list, or a JSON object containing rows, data, or transactions."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON export: {filepath}") from exc
    if isinstance(payload, dict):
        payload = next((payload[key] for key in ("transactions", "rows", "data", "records") if isinstance(payload.get(key), list)), None)
    if not isinstance(payload, list):
        raise ValueError("JSON export must be a list of transaction objects, or contain transactions, rows, data, or records.")
    if not all(isinstance(row, dict) for row in payload):
        raise ValueError("JSON export rows must be objects with named fields.")
    return pd.DataFrame(payload)


def load_excel(filepath: str | Path) -> pd.DataFrame:
    """
    Read an Excel workbook (.xlsx, .xls) from the supplied path and return its
    primary worksheet contents as a DataFrame.

    Preserves source columns, rows, data types, and formatting without modification.

    Parameters
    ----------
    filepath : str | Path
        Filesystem path to the Excel workbook.

    Returns
    -------
    pd.DataFrame
        Raw tabular representation of the primary worksheet contents.

    Raises
    ------
    FileNotFoundError
        If the file does not exist or is not a regular file.
    ValueError
        If the file is empty, corrupted, or not a valid Excel workbook.
    """
    path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {filepath}")

    try:
        # Load the primary sheet deterministically (sheet_name=0) to align with SME accounting export norms.
        df = pd.read_excel(path, sheet_name=0)
    except (zipfile.BadZipFile, ImportError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted Excel file: {filepath}") from exc

    # Surface an explicit error if the worksheet contains no columns and no rows.
    if df.empty and len(df.columns) == 0:
        raise ValueError(f"Excel sheet contains no data: {filepath}")

    return df


def parse_tally_xml(filepath: str | Path) -> pd.DataFrame:
    """
    Parse a Tally ERP 9 / TallyPrime XML export file into a tabular DataFrame.

    Extracts double-entry transaction rows (one row per ledger entry in each voucher),
    preserving voucher metadata and debit/credit semantics.

    Parameters
    ----------
    filepath : str | Path
        Filesystem path to the Tally XML export file.

    Returns
    -------
    pd.DataFrame
        DataFrame where each row represents a ledger posting with parent voucher context.

    Raises
    ------
    FileNotFoundError
        If the file does not exist or is not a regular file.
    ValueError
        If the XML file is empty, corrupted, or cannot be parsed.
    """
    path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(f"Tally XML file not found: {filepath}")

    if path.stat().st_size == 0:
        raise ValueError(f"Tally XML file is empty: {filepath}")

    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Malformed or invalid Tally XML file: {filepath}") from exc

    def _get_child_text(element: ET.Element, tag_names: tuple[str, ...]) -> str | None:
        """Find the text of the first child element matching any tag name in tag_names (ignoring namespace)."""
        for child in element:
            tag = child.tag.split("}")[-1].upper()
            if tag in tag_names and child.text is not None:
                val = child.text.strip()
                if val:
                    return val
        return None

    columns = [
        "voucher_number",
        "date",
        "voucher_type",
        "reference_no",
        "party_name",
        "ledger_name",
        "amount",
        "debit_credit",
        "narration",
    ]

    rows: list[dict] = []

    # Find all VOUCHER elements anywhere in the document, regardless of XML namespaces.
    voucher_index = 0
    for elem in root.iter():
        if elem.tag.split("}")[-1].upper() != "VOUCHER":
            continue

        voucher = elem
        voucher_index += 1

        # Voucher-level header metadata
        v_date = _get_child_text(voucher, ("DATE",))
        v_num = _get_child_text(voucher, ("VOUCHERNUMBER", "VCHNUMBER")) or voucher.attrib.get("VCHNUMBER")
        # Manual Tally vouchers may omit a number.  Keep the voucher traceable
        # instead of producing null IDs that are later discarded by cleaning.
        if not v_num:
            v_num = f"TALLY-UNNUMBERED-{voucher_index:06d}"
        v_type = _get_child_text(voucher, ("VOUCHERTYPENAME", "VCHTYPE")) or voucher.attrib.get("VCHTYPE")
        v_ref = _get_child_text(voucher, ("REFERENCE", "REFERENCENUMBER"))
        v_party = _get_child_text(voucher, ("PARTYLEDGERNAME", "PARTYNAME"))
        v_narration = _get_child_text(voucher, ("NARRATION",))

        # Ledger entries within the voucher
        ledger_entries = [
            child for child in voucher
            if child.tag.split("}")[-1].upper().endswith("LEDGERENTRIES.LIST")
        ]

        for entry in ledger_entries:
            ledger_name = _get_child_text(entry, ("LEDGERNAME",))
            amt_str = _get_child_text(entry, ("AMOUNT",))
            is_deemed_positive = _get_child_text(entry, ("ISDEEMEDPOSITIVE",))

            # Parse amount and resolve Debit/Credit semantics
            if amt_str is not None:
                try:
                    numeric_amt = float(amt_str.replace(",", ""))
                    amount = abs(numeric_amt)
                except ValueError:
                    numeric_amt = None
                    amount = amt_str
            else:
                numeric_amt = None
                amount = None

            # In Tally: ISDEEMEDPOSITIVE == "Yes" is Debit, "No" is Credit.
            # If ISDEEMEDPOSITIVE is absent, negative amounts represent Debit in Tally exports.
            if is_deemed_positive is not None:
                debit_credit = "Dr" if is_deemed_positive.strip().lower() in ("yes", "true", "1") else "Cr"
            elif numeric_amt is not None:
                debit_credit = "Dr" if numeric_amt < 0 else "Cr"
            else:
                debit_credit = None

            rows.append({
                "voucher_number": v_num,
                "date": v_date,
                "voucher_type": v_type,
                "reference_no": v_ref,
                "party_name": v_party,
                "ledger_name": ledger_name,
                "amount": amount,
                "debit_credit": debit_credit,
                "narration": v_narration,
            })

    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def detect_source_format(filepath: str | Path) -> str:
    """
    Detect the source format of an input file to determine the appropriate loader.

    Parameters
    ----------
    filepath : str | Path
        Filesystem path to the input file.

    Returns
    -------
    str
        One of the canonical format identifiers: "csv", "excel", or "tally_xml".

    Raises
    ------
    FileNotFoundError
        If the file does not exist or is not a regular file.
    ValueError
        If the file extension is missing, unsupported, or if an XML file is not recognized
        as a valid Tally export.
    """
    path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return "csv"

    if suffix in (".tsv", ".txt"):
        return "delimited"

    if suffix == ".json":
        return "json"

    if suffix in (".xlsx", ".xls"):
        return "excel"

    if suffix == ".xml":
        # Lightweight sniff: inspect the first 4 KB for Tally signatures
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                header = f.read(4096).upper()
        except Exception as exc:
            raise ValueError(f"Unable to read XML file: {filepath}") from exc

        tally_markers = ("<ENVELOPE", "<TALLYMESSAGE", "<VOUCHER")
        if any(marker in header for marker in tally_markers):
            return "tally_xml"
        raise ValueError(
            f"Unsupported XML schema: file is not a recognized Tally XML export: {filepath}"
        )

    raise ValueError(f"Unsupported file format: '{suffix}' for {filepath}")


CANONICAL_ALIASES: dict[str, list[str]] = {
    "transaction_id": [
        "transaction_id", "transactionid", "txn_id", "txnid", "txn_no",
        "voucher_no", "voucher_number", "voucherno", "vouchernumber", "id",
    ],
    "entry_date": [
        "entry_date", "entrydate", "date", "posting_date", "postingdate",
        "txn_date", "txndate", "transaction_date", "transactiondate", "vch_date",
    ],
    "voucher_type": [
        "voucher_type", "vouchertype", "vch_type", "type", "trans_type", "transaction_type",
    ],
    "account_head": [
        "account_head", "accounthead", "account", "account_name", "accountname",
        "ledger", "ledger_name", "ledgername", "particulars", "head_of_account",
    ],
    "counterparty_name": [
        "counterparty_name", "counterparty", "party", "party_name", "partyname",
        "vendor", "vendor_name", "customer", "customer_name", "supplier", "supplier_name",
    ],
    "amount": [
        "amount", "value", "txn_amount", "transaction_amount", "net_amount",
        "total_amount", "debit_amount", "credit_amount",
    ],
    "taxable_amount": ["taxable_amount", "taxable_value", "base_amount", "assessable_value"],
    "gst_amount": ["gst_amount", "gst_value", "tax_amount", "tax"],
    "gst_rate": ["gst_rate", "tax_rate", "gst_percent", "tax_percent"],
    "debit_credit": [
        "debit_credit", "dr_cr", "dr/cr", "dc", "type_dr_cr", "debit/credit",
    ],
    "narration": [
        "narration", "description", "remarks", "memo", "note", "notes",
    ],
    "reference_no": [
        "reference_no", "referenceno", "reference", "ref_no", "refno", "ref",
        "invoice_no", "invoiceno", "inv_no", "bill_no",
    ],
    "posting_timestamp": [
        "posting_timestamp", "timestamp", "created_at", "entry_time",
    ],
    "account_group": [
        "account_group", "group", "group_name", "category",
    ],
    "counterparty_gstin": [
        "counterparty_gstin", "gstin", "gst_no", "party_gstin",
    ],
    "created_by": [
        "created_by", "user", "entered_by", "username",
    ],
    "currency": [
        "currency", "curr",
    ],
}


def map_columns_to_schema(
    df: pd.DataFrame,
    source_format: str,
    *,
    reviewed_mapping_applied: bool = False,
) -> pd.DataFrame:
    """
    Map source-specific column names in a DataFrame to canonical schema names.

    Preserves unmapped/unknown columns, row values, data types, and row order.

    Parameters
    ----------
    df : pd.DataFrame
        Source DataFrame to map.
    source_format : str
        Source format identifier.
    reviewed_mapping_applied : bool
        Whether an explicit, user-reviewed mapping has already created
        canonical columns. In that case, preserve remaining similarly named
        source columns as evidence instead of treating them as an automatic
        mapping collision.

    Returns
    -------
    pd.DataFrame
        DataFrame with mapped canonical column headers.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If source_format is unsupported, if no columns can be mapped, or if
        multiple source columns collide onto the same canonical target.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    valid_formats = ("csv", "delimited", "json", "excel", "tally_xml")
    if source_format not in valid_formats:
        raise ValueError(
            f"Unsupported source format: '{source_format}'. Expected one of {valid_formats}"
        )

    if df.empty and len(df.columns) == 0:
        return df.copy()

    # Common SME exports represent money in separate Debit Amount and Credit
    # Amount columns.  Collapse them into the canonical amount/direction pair
    # before applying the regular alias map.
    work = df.copy()
    normalized_names = {
        col: str(col).strip().lower().replace(" ", "_").replace("-", "_")
        for col in work.columns
    }
    debit_col = next((c for c, n in normalized_names.items() if n == "debit_amount"), None)
    credit_col = next((c for c, n in normalized_names.items() if n == "credit_amount"), None)
    explicit_amount = any(n == "amount" for n in normalized_names.values())
    if debit_col is not None and credit_col is not None and not explicit_amount:
        debit_values = pd.to_numeric(work[debit_col], errors="coerce")
        credit_values = pd.to_numeric(work[credit_col], errors="coerce")
        debit_present = debit_values.notna() & debit_values.ne(0)
        credit_present = credit_values.notna() & credit_values.ne(0)
        work["amount"] = debit_values.where(debit_present, credit_values).abs()
        work["debit_credit"] = np.where(debit_present, "Dr", np.where(credit_present, "Cr", None))

    mapping: dict[str, str] = {}
    canonical_to_sources: dict[str, list[str]] = {}
    canonical_targets_present = set()
    if reviewed_mapping_applied:
        canonical_targets_present = {
            str(column).strip().lower().replace(" ", "_").replace("-", "_")
            for column in work.columns
        }.intersection(CANONICAL_ALIASES)

    for orig_col in work.columns:
        clean_name = str(orig_col).strip().lower().replace(" ", "_").replace("-", "_")
        # The source debit/credit columns are retained as evidence, but must
        # not each independently collide onto canonical `amount`.
        if debit_col is not None and credit_col is not None and not explicit_amount and orig_col in (debit_col, credit_col):
            continue
        for canonical_field, aliases in CANONICAL_ALIASES.items():
            # A reviewed import mapping may have already introduced this
            # canonical column. Preserve other source fields as evidence
            # instead of creating an avoidable alias collision.
            if canonical_field in canonical_targets_present and clean_name != canonical_field:
                continue
            if clean_name in aliases:
                mapping[orig_col] = canonical_field
                canonical_to_sources.setdefault(canonical_field, []).append(str(orig_col))
                break

    # Check for collision where multiple source columns map to the same canonical target
    conflicts = {
        target: sources for target, sources in canonical_to_sources.items()
        if len(sources) > 1
    }
    if conflicts:
        raise ValueError(
            f"Ambiguous column mapping: multiple source columns map to the same canonical field: {conflicts}"
        )

    # If source has columns but not a single one was recognized
    if not mapping and len(df.columns) > 0:
        raise ValueError("No canonical columns could be mapped from source DataFrame")

    # Ensure the resulting columns will not collide with an already existing unmapped column
    final_cols = [mapping.get(c, c) for c in work.columns]
    if len(final_cols) != len(set(final_cols)):
        raise ValueError(
            f"Column renaming results in duplicate column names: {final_cols}"
        )

    return work.rename(columns=mapping)


def apply_reviewed_column_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Apply a user-reviewed canonical-to-source mapping without dropping source evidence."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("A reviewed column mapping is required.")
    valid_targets = set(CANONICAL_ALIASES)
    invalid_targets = sorted(set(mapping).difference(valid_targets))
    if invalid_targets:
        raise ValueError(f"Unknown canonical fields in reviewed mapping: {', '.join(invalid_targets)}")
    source_columns = [str(value) for value in mapping.values()]
    if len(source_columns) != len(set(source_columns)):
        raise ValueError("Each reviewed source column can map to only one LedgerLens field.")
    missing_sources = [source for source in source_columns if source not in df.columns]
    if missing_sources:
        raise ValueError(f"Reviewed mapping references missing source columns: {', '.join(missing_sources)}")
    return df.rename(columns={source: canonical for canonical, source in mapping.items()})


def standardize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the canonical 'entry_date' column to datetime64[ns] normalized to
    calendar date (midnight 00:00:00).

    Preserves all other columns, row count, and row ordering.

    Parameters
    ----------
    df : pd.DataFrame
        Canonical-column DataFrame containing 'entry_date'.

    Returns
    -------
    pd.DataFrame
        Defensive copy of df with standardized 'entry_date'.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If the required 'entry_date' column is missing from df.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    if "entry_date" not in df.columns:
        raise ValueError("DataFrame missing required column: 'entry_date'")

    res = df.copy()

    if res.empty:
        res["entry_date"] = pd.to_datetime(res["entry_date"], errors="coerce")
        return res

    # Pre-process raw integers/floats (e.g. 20250401) to strings so they are not parsed as epoch nanoseconds
    def _clean_date_val(v):
        if pd.isna(v) or v == "":
            return pd.NaT
        if isinstance(v, (int, float)):
            return str(int(v))
        return str(v).strip()

    cleaned_series = res["entry_date"].apply(_clean_date_val)

    # Parse with format='mixed' and dayfirst=True to follow standard accounting convention
    parsed_dates = pd.to_datetime(
        cleaned_series,
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )

    # Normalize to midnight (calendar date semantics in datetime64[ns])
    res["entry_date"] = parsed_dates.dt.normalize()

    return res


def standardize_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the canonical 'amount', 'debit_credit', and 'currency' columns.

    Converts 'amount' to non-negative float64 magnitudes, resolves and normalizes
    'debit_credit' to 'Dr' or 'Cr', and ensures 'currency' defaults to 'INR'.

    Preserves all other columns, row count, and row ordering.

    Parameters
    ----------
    df : pd.DataFrame
        Canonical-column DataFrame containing 'amount'.

    Returns
    -------
    pd.DataFrame
        Defensive copy of df with standardized monetary representations.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If the required 'amount' column is missing from df.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    if "amount" not in df.columns:
        raise ValueError("DataFrame missing required column: 'amount'")

    res = df.copy()

    if res.empty:
        res["amount"] = res["amount"].astype("float64")
        if "debit_credit" not in res.columns:
            res["debit_credit"] = None
        if "currency" not in res.columns:
            res["currency"] = None
        return res

    has_dc = "debit_credit" in res.columns
    has_curr = "currency" in res.columns

    clean_amounts: list[float] = []
    clean_dcs: list[str | None] = []
    clean_currs: list[str] = []

    for idx, row in res.iterrows():
        raw_val = row["amount"]
        raw_dc = row["debit_credit"] if has_dc else None
        raw_curr = row["currency"] if has_curr else None

        # Step 1: Parse amount, negative indicator, and currency symbol
        if pd.isna(raw_val) or raw_val == "":
            amt_val = np.nan
            is_neg = False
            detected_curr = None
        elif isinstance(raw_val, (int, float)):
            amt_val = abs(float(raw_val))
            is_neg = raw_val < 0
            detected_curr = None
        else:
            s = str(raw_val).strip().strip("'\"")
            is_neg = False

            # Currency symbols
            detected_curr = None
            if "₹" in s:
                detected_curr = "INR"
                s = s.replace("₹", "")
            elif "$" in s:
                detected_curr = "USD"
                s = s.replace("$", "")
            elif "€" in s:
                detected_curr = "EUR"
                s = s.replace("€", "")
            elif "£" in s:
                detected_curr = "GBP"
                s = s.replace("£", "")

            # Currency symbols can precede accounting parentheses, e.g.
            # `₹(25,000)`.  Strip them before checking the sign wrapper.
            s = s.strip()
            if s.startswith("(") and s.endswith(")"):
                is_neg = True
                s = s[1:-1].strip()

            if "-" in s:
                is_neg = True
                s = s.replace("-", "")

            s = s.replace(",", "").strip()
            try:
                amt_val = abs(float(s))
            except ValueError:
                amt_val = np.nan

        clean_amounts.append(amt_val)

        # Step 2: Resolve Debit / Credit semantics
        norm_dc = None
        if pd.notna(raw_dc) and str(raw_dc).strip() != "":
            dc_str = str(raw_dc).strip().lower()
            if dc_str in ("dr", "debit", "d"):
                norm_dc = "Dr"
            elif dc_str in ("cr", "credit", "c"):
                norm_dc = "Cr"

        # If explicit Dr/Cr was not valid/provided, fallback to negative indicator
        if norm_dc is None and is_neg:
            norm_dc = "Dr"

        clean_dcs.append(norm_dc)

        # Step 3: Resolve Currency
        if pd.notna(raw_curr) and str(raw_curr).strip() != "":
            final_curr = str(raw_curr).strip().upper()
        else:
            final_curr = detected_curr or "INR"

        clean_currs.append(final_curr)

    res["amount"] = pd.Series(clean_amounts, index=res.index, dtype="float64")
    res["debit_credit"] = pd.Series(clean_dcs, index=res.index, dtype="object")
    res["currency"] = pd.Series(clean_currs, index=res.index, dtype="object")

    return res


def _normalize_account_string(val: any) -> any:
    """Conservative typographical normalization for account and counterparty names."""
    if pd.isna(val) or val == "":
        return None
    if isinstance(val, (int, float)):
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(val)

    s = str(val).strip().strip("'\"")
    if not s:
        return None

    # Normalize whitespace: collapse multiple spaces, tabs, newlines, non-breaking spaces
    s = re.sub(r"[\s\u00a0]+", " ", s)

    # Uppercase
    s = s.upper()

    # Remove trailing period(s) at end of string
    s = re.sub(r"\.+$", "", s)

    # Normalize dots in standard corporate abbreviations
    s = re.sub(r"\bLTD\.", "LTD", s)
    s = re.sub(r"\bPVT\.", "PVT", s)
    s = re.sub(r"\bCORP\.", "CORP", s)
    s = re.sub(r"\bINC\.", "INC", s)
    s = re.sub(r"\bCO\.", "CO", s)

    # Normalize spacing around hyphens that have whitespace
    s = re.sub(r"\s+-\s+", " - ", s)

    # Normalize spacing around ampersands
    s = re.sub(r"\s*&\s*", " & ", s)

    return s.strip()


def normalize_account_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize textual representation of account_head, counterparty_name, and account_group.

    Reduces typographical variation while strictly preserving branch/entity distinctions,
    Unicode characters, and numeric identifiers. Preserves all other columns, row count,
    and row ordering.

    Parameters
    ----------
    df : pd.DataFrame
        Canonical-column DataFrame containing 'account_head'.

    Returns
    -------
    pd.DataFrame
        Defensive copy of df with normalized account names.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If the required 'account_head' column is missing from df.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    if "account_head" not in df.columns:
        raise ValueError("DataFrame missing required column: 'account_head'")

    res = df.copy()

    if res.empty:
        return res

    target_cols = [
        col for col in ("account_head", "counterparty_name", "account_group")
        if col in res.columns
    ]

    for col in target_cols:
        res[col] = res[col].apply(_normalize_account_string)

    return res


REQUIRED_CANONICAL_COLUMNS: list[str] = [
    "transaction_id",
    "entry_date",
    "account_head",
    "amount",
    "debit_credit",
]


def validate_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Validate that a normalized DataFrame satisfies the structural and typing requirements
    of the canonical transaction schema.

    Parameters
    ----------
    df : pd.DataFrame
        The normalized DataFrame to validate.

    Returns
    -------
    tuple[bool, list[str]]
        A tuple of (is_valid, errors_list).

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    errors: list[str] = []

    # Check 1: Empty DataFrame check
    if df.empty and len(df.columns) == 0:
        return (False, ["DataFrame is completely empty (0 rows, 0 columns)"])

    if df.empty:
        return (False, ["DataFrame contains required columns but has 0 records"])

    # Check 2: Duplicate columns
    col_counts = pd.Series(df.columns).value_counts()
    dupes = col_counts[col_counts > 1].index.tolist()
    if dupes:
        errors.append(f"Duplicate column names detected: {dupes}")
        return (False, errors)

    # Check 3: Required columns presence
    for col in REQUIRED_CANONICAL_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: '{col}'")

    # If any required columns are missing, return early
    if errors:
        return (False, errors)

    # Check 4: Data type validation
    # 4a. amount must be numeric
    if not pd.api.types.is_numeric_dtype(df["amount"]):
        errors.append(
            f"Column 'amount' has non-numeric dtype: '{df['amount'].dtype}'. Expected numeric (float64)."
        )

    # 4b. entry_date must be datetimelike
    if not pd.api.types.is_datetime64_any_dtype(df["entry_date"]):
        errors.append(
            f"Column 'entry_date' has invalid dtype: '{df['entry_date'].dtype}'. Expected datetime64[ns]."
        )

    # 4c. debit_credit valid values check (only if present and non-null)
    if "debit_credit" in df.columns:
        valid_dc = {"Dr", "Cr"}
        actual_dc = set(df["debit_credit"].dropna().unique())
        invalid_dc = actual_dc - valid_dc
        if invalid_dc:
            errors.append(
                f"Column 'debit_credit' contains invalid directional values: {sorted(list(invalid_dc))}. Expected 'Dr' or 'Cr'."
            )

    is_valid = len(errors) == 0
    return (is_valid, errors)


def generate_ingestion_report(df: pd.DataFrame) -> dict:
    """
    Generate an informational ingestion and data-quality summary report for a DataFrame.

    Produces a deterministic, JSON-serializable dictionary covering dataset dimensions,
    date ranges, missing value counts, duplicate transaction IDs, invalid record counts,
    and source file information.

    Does not modify, clean, drop, or impute any data in the input DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to inspect.

    Returns
    -------
    dict
        Structured ingestion and data-quality report.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    total_rows = int(len(df))
    total_columns = int(len(df.columns))

    # 1. Date Range
    min_date = None
    max_date = None
    if "entry_date" in df.columns and not df.empty:
        valid_dates = df["entry_date"].dropna()
        if not valid_dates.empty:
            try:
                min_date = valid_dates.min().strftime("%Y-%m-%d")
                max_date = valid_dates.max().strftime("%Y-%m-%d")
            except Exception:
                min_date = str(valid_dates.min())[:10]
                max_date = str(valid_dates.max())[:10]
    date_range = {"min": min_date, "max": max_date}

    # 2. Missing Values
    missing_values = {str(col): int(df[col].isna().sum()) for col in df.columns}

    # 3. Duplicate Transaction IDs
    if "transaction_id" in df.columns and not df.empty:
        id_series = df["transaction_id"].dropna()
        counts = id_series.value_counts()
        dupe_ids = sorted([str(x) for x in counts[counts > 1].index.tolist()])
        dupe_rows_count = int(df["transaction_id"].duplicated(keep=False).sum())
    else:
        dupe_ids = []
        dupe_rows_count = 0

    duplicate_transaction_ids = {
        "count": dupe_rows_count,
        "unique_duplicate_ids": dupe_ids,
        "unique_duplicate_id_count": int(len(dupe_ids)),
    }

    # 4. Invalid Records (rows with missing core required fields)
    core_cols = ["transaction_id", "entry_date", "account_head", "amount", "debit_credit"]
    core_present = [c for c in core_cols if c in df.columns]

    if core_present and not df.empty:
        invalid_mask = df[core_present].isna().any(axis=1)
        invalid_count = int(invalid_mask.sum())
        details = {f"missing_{c}": int(df[c].isna().sum()) for c in core_present}
    else:
        invalid_count = 0
        details = {f"missing_{c}": 0 for c in core_present}

    invalid_records = {
        "count": invalid_count,
        "details": details,
    }

    # 5. Source Information
    if "source_file" in df.columns and not df.empty:
        source_files = sorted(
            [str(x) for x in df["source_file"].dropna().unique() if str(x).strip()]
        )
    else:
        source_files = []

    source_information = {
        "source_files": source_files,
        "total_source_files": int(len(source_files)),
    }

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "date_range": date_range,
        "missing_values": missing_values,
        "duplicate_transaction_ids": duplicate_transaction_ids,
        "invalid_records": invalid_records,
        "source_information": source_information,
    }


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in a normalized DataFrame according to financial audit standards.

    Applies conservative, field-by-field policies:
    - Drops unrecoverable rows missing critical core fields (transaction_id, entry_date, account_head, amount).
    - Never fabricates or imputes financial amounts (no zero/mean/median imputation).
    - Defaults missing debit_credit to 'Dr' and missing currency to 'INR'.
    - Replaces missing counterparty_name with 'Unknown' for downstream aggregation safety.
    - Preserves missingness (NaN/None/NaT) for optional audit metadata (narration, reference_no, gstin, etc.).
    - Returns a defensive copy preserving row order and dtypes.

    Parameters
    ----------
    df : pd.DataFrame
        The normalized DataFrame to clean.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    res = df.copy()

    if res.empty:
        return res

    # 1. Reject rows missing core critical fields that cannot be inferred
    critical_fields = [
        col for col in ("transaction_id", "entry_date", "account_head", "amount")
        if col in res.columns
    ]
    if critical_fields:
        res = res.dropna(subset=critical_fields)

    if res.empty:
        return res.reset_index(drop=True)

    # 2. Handle debit_credit default
    if "debit_credit" in res.columns:
        res["debit_credit"] = res["debit_credit"].fillna("Dr")

    # 3. Handle currency default
    if "currency" in res.columns:
        res["currency"] = res["currency"].fillna("INR")

    # 4. Handle counterparty_name placeholder
    if "counterparty_name" in res.columns:
        res["counterparty_name"] = (
            res["counterparty_name"].replace("", "Unknown").fillna("Unknown")
        )

    # 5. Optional metadata fields remain missing (None / NaN / NaT)
    # narration, reference_no, posting_timestamp, counterparty_gstin, account_group, created_by, source_file

    return res.reset_index(drop=True)


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows from a DataFrame, preserving the first occurrence.

    Compares all columns currently present in the DataFrame. Does not perform fuzzy
    matching or near-duplicate detection, leaving suspiciously similar transactions
    intact for downstream audit detectors.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to deduplicate.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with exact duplicate rows removed and continuous index.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    if df.empty:
        return df.copy()

    return df.drop_duplicates(keep="first").reset_index(drop=True)


def compute_vendor_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute normal behavioral baselines for each counterparty/vendor.

    Calculates transaction count, mean, median, and sample standard deviation (ddof=1)
    for monetary amounts per counterparty. Excludes 'Unknown' counterparties to avoid
    creating distorted synthetic baselines.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame containing 'counterparty_name' and 'amount'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['counterparty_name', 'transaction_count', 'mean_amount', 'median_amount', 'std_amount']
        sorted alphabetically by counterparty_name.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If 'counterparty_name' or 'amount' is missing from df.columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    if "counterparty_name" not in df.columns:
        raise ValueError("DataFrame missing required column: 'counterparty_name'")

    if "amount" not in df.columns:
        raise ValueError("DataFrame missing required column: 'amount'")

    baseline_cols = [
        "counterparty_name",
        "transaction_count",
        "mean_amount",
        "median_amount",
        "std_amount",
    ]

    if df.empty:
        return pd.DataFrame(columns=baseline_cols).astype({
            "counterparty_name": "object",
            "transaction_count": "int64",
            "mean_amount": "float64",
            "median_amount": "float64",
            "std_amount": "float64",
        })

    # Filter out 'Unknown', empty strings, and null counterparties
    valid_mask = (
        df["counterparty_name"].notna()
        & (df["counterparty_name"] != "Unknown")
        & (df["counterparty_name"] != "")
    )
    filtered = df[valid_mask]

    if filtered.empty:
        return pd.DataFrame(columns=baseline_cols).astype({
            "counterparty_name": "object",
            "transaction_count": "int64",
            "mean_amount": "float64",
            "median_amount": "float64",
            "std_amount": "float64",
        })

    # Groupby aggregation
    grouped = filtered.groupby("counterparty_name")["amount"]

    agg_df = grouped.agg(
        transaction_count="count",
        mean_amount="mean",
        median_amount="median",
        std_amount=lambda s: s.std(ddof=1),
    ).reset_index()

    agg_df["transaction_count"] = agg_df["transaction_count"].astype("int64")
    agg_df["mean_amount"] = agg_df["mean_amount"].astype("float64")
    agg_df["median_amount"] = agg_df["median_amount"].astype("float64")
    agg_df["std_amount"] = agg_df["std_amount"].astype("float64")

    # Deterministic sorting
    agg_df = agg_df.sort_values("counterparty_name").reset_index(drop=True)

    return agg_df[baseline_cols]


def compute_account_pair_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute relational frequency for each unique (account_head, counterparty_name) pair.

    Calculates transaction count per account-to-counterparty relationship.
    Excludes 'Unknown', empty strings, and null counterparties to avoid creating
    misleading synthetic relationships.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame containing 'account_head' and 'counterparty_name'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['account_head', 'counterparty_name', 'pair_transaction_count']
        sorted alphabetically by account_head then counterparty_name.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If 'account_head' or 'counterparty_name' is missing from df.columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    if "account_head" not in df.columns:
        raise ValueError("DataFrame missing required column: 'account_head'")

    if "counterparty_name" not in df.columns:
        raise ValueError("DataFrame missing required column: 'counterparty_name'")

    pair_cols = ["account_head", "counterparty_name", "pair_transaction_count"]

    if df.empty:
        return pd.DataFrame(columns=pair_cols).astype({
            "account_head": "object",
            "counterparty_name": "object",
            "pair_transaction_count": "int64",
        })

    # Filter out null, empty strings, and 'Unknown' counterparties
    valid_mask = (
        df["account_head"].notna()
        & (df["account_head"] != "")
        & df["counterparty_name"].notna()
        & (df["counterparty_name"] != "Unknown")
        & (df["counterparty_name"] != "")
    )
    filtered = df[valid_mask]

    if filtered.empty:
        return pd.DataFrame(columns=pair_cols).astype({
            "account_head": "object",
            "counterparty_name": "object",
            "pair_transaction_count": "int64",
        })

    # Groupby size aggregation
    agg_df = (
        filtered.groupby(["account_head", "counterparty_name"])
        .size()
        .reset_index(name="pair_transaction_count")
    )

    agg_df["pair_transaction_count"] = agg_df["pair_transaction_count"].astype("int64")

    # Deterministic sorting
    agg_df = agg_df.sort_values(["account_head", "counterparty_name"]).reset_index(drop=True)

    return agg_df[pair_cols]

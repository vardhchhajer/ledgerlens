"""
QA Verification Suite — Agent 2: Normalization & Validation (Functions 6–10)
=============================================================================
This test module verifies the core ingestion normalization and validation contracts
for Functions 6–10 in backend.app.ingestion.loaders:
  6. standardize_dates
  7. standardize_amounts
  8. normalize_account_names
  9. validate_schema
  10. generate_ingestion_report

Verification Coverage:
----------------------
1. Diverse Date Formats:
   - ISO formats (YYYY-MM-DD, ISO with time components, ISO with slashes)
   - DD/MM/YYYY Indian accounting conventions (unambiguous and ambiguous dates)
   - MM/DD/YYYY unambiguous dates (fallback when day > 12)
   - Excel and Tally compact integers/floats (e.g. 20250401)
   - Leap years (Feb 29 valid leap years, century leap years, non-leap year rejection)
   - Invalid dates (calendar overflows, unparseable strings, missing/null values)
   - Immutability and column preservation

2. Currency Notation & Amount Standardization:
   - Indian currency notation (Lakhs, Crores, spaced rupee symbol: ₹1,00,000.50)
   - Negative amounts (string negative, numeric float/int, negative rupee strings)
   - Accounting parentheses ((1200.00), (₹1,00,000.50))
   - Dr/Cr precedence (explicit Dr/Cr overrides negative signs; casing variations)
   - Multi-currency detection (USD, EUR, GBP) and INR default
   - Zero preservation vs missing value NaN preservation
   - Immutability and column preservation

3. Account Name Normalization:
   - Trimming, whitespace collapse, tabs/newlines, quotes stripping, uppercase
   - Legal suffixes preservation (LIMITED, TECHNOLOGIES, LLC, LLP, PVT LTD, PLC)
   - Corporate abbreviation dot removal (LTD., PVT., CORP., INC., CO.)
   - Branch code and location distinction preservation (hyphen safety, branch numbers)
   - Ampersand spacing normalization without converting to 'AND'
   - Target columns isolation (account_head, counterparty_name, account_group)
   - Idempotency and non-mutation

4. Schema Validation:
   - Required canonical columns presence vs missing
   - Optional columns presence vs complete absence
   - Extra/unmapped columns permissiveness
   - Duplicate column names detection
   - Return type invariant: tuple[bool, list[str]]
   - Data type validation (amount numeric, entry_date datetime, debit_credit Dr/Cr)
   - Empty DataFrame diagnostics and non-mutation

5. Ingestion Report:
   - Mathematical verification: total_rows == len(df), total_columns == len(df.columns)
   - Mathematical verification: date_range min/max matches valid entry_date min/max
   - Mathematical verification: missing_values counts per column, total sum equality
   - Mathematical verification: duplicate_transaction_ids counts and unique IDs
   - Mathematical verification: invalid_records count and core column breakdown
   - Source information file listing and counts
   - JSON-serializability (FastAPI readiness) and non-mutation

6. End-to-End Chained Pipeline Integration (Functions 6 -> 7 -> 8 -> 9 -> 10)
"""

from datetime import date
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.app.ingestion.loaders import (
    generate_ingestion_report,
    normalize_account_names,
    standardize_amounts,
    standardize_dates,
    validate_schema,
    REQUIRED_CANONICAL_COLUMNS,
)


# =============================================================================
# Helper Fixtures & Factories
# =============================================================================

def _build_valid_canonical_df(n_rows: int = 4) -> pd.DataFrame:
    """Build a fully conforming canonical DataFrame for baseline testing."""
    records = []
    base_date = pd.Timestamp("2025-04-01")
    for i in range(n_rows):
        records.append({
            "transaction_id": f"TX{i+1:04d}",
            "entry_date": base_date + pd.Timedelta(days=i),
            "account_head": f"ACCOUNT HEAD {i+1}",
            "amount": float(10000 * (i + 1)),
            "debit_credit": "Dr" if i % 2 == 0 else "Cr",
            "counterparty_name": f"COUNTERPARTY {i+1} LTD",
            "currency": "INR",
            "source_file": "audit_ledger_2025.xlsx",
        })
    return pd.DataFrame(records)


# =============================================================================
# 1. DIVERSE DATE FORMATS (standardize_dates)
# =============================================================================

class TestDateStandardizerQA:
    """Rigorous QA tests for Function 6: standardize_dates."""

    def test_date_iso_formats(self):
        """ISO YYYY-MM-DD, ISO with timestamps, and ISO slashes normalize to midnight."""
        df = pd.DataFrame({
            "entry_date": [
                "2025-01-15",
                "2025-12-31",
                "2025-04-01T15:30:45",
                "2025-06-20 23:59:59",
                "2025/08/10",
            ],
            "amount": [100.0, 200.0, 300.0, 400.0, 500.0],
        })

        res = standardize_dates(df)

        assert pd.api.types.is_datetime64_any_dtype(res["entry_date"])
        assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-01-15 00:00:00")
        assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-12-31 00:00:00")
        assert res.iloc[2]["entry_date"] == pd.Timestamp("2025-04-01 00:00:00")
        assert res.iloc[3]["entry_date"] == pd.Timestamp("2025-06-20 00:00:00")
        assert res.iloc[4]["entry_date"] == pd.Timestamp("2025-08-10 00:00:00")

    def test_date_dd_mm_yyyy_indian_format(self):
        """DD/MM/YYYY and DD-MM-YYYY follow standard Indian accounting day-first convention."""
        df = pd.DataFrame({
            "entry_date": [
                "15/08/2025",  # Indian Independence Day
                "31/03/2025",  # Financial Year-End
                "01-04-2025",  # Financial Year-Start
                "05/06/2025",  # Ambiguous: must resolve to 5th June 2025
                "01/02/2025",  # Ambiguous: must resolve to 1st Feb 2025
            ]
        })

        res = standardize_dates(df)

        assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-08-15")
        assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-03-31")
        assert res.iloc[2]["entry_date"] == pd.Timestamp("2025-04-01")
        assert res.iloc[3]["entry_date"] == pd.Timestamp("2025-06-05")
        assert res.iloc[4]["entry_date"] == pd.Timestamp("2025-02-01")

    def test_date_mm_dd_yyyy_unambiguous(self):
        """MM/DD/YYYY where day > 12 cleanly parses when month is obvious."""
        df = pd.DataFrame({
            "entry_date": [
                "08/25/2025",  # August 25, 2025 (25 > 12, cannot be month)
                "11/30/2025",  # November 30, 2025
                "07-28-2025",  # July 28, 2025
            ]
        })

        res = standardize_dates(df)

        assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-08-25")
        assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-11-30")
        assert res.iloc[2]["entry_date"] == pd.Timestamp("2025-07-28")

    def test_date_excel_and_tally_integers(self):
        """Tally compact YYYYMMDD integers and floats convert safely without epoch distortion."""
        df = pd.DataFrame({
            "entry_date": [
                20250401,
                20251231,
                20240229,  # Leap year
                20250401.0,
                "20250715",
            ]
        })

        res = standardize_dates(df)

        assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-04-01")
        assert res.iloc[1]["entry_date"] == pd.Timestamp("2025-12-31")
        assert res.iloc[2]["entry_date"] == pd.Timestamp("2024-02-29")
        assert res.iloc[3]["entry_date"] == pd.Timestamp("2025-04-01")
        assert res.iloc[4]["entry_date"] == pd.Timestamp("2025-07-15")

    def test_date_leap_years(self):
        """Leap day (Feb 29) is valid in leap years (2024, 2000) and rejected in non-leap years."""
        df = pd.DataFrame({
            "entry_date": [
                "2024-02-29",  # Valid leap year ISO
                "29/02/2024",  # Valid leap year DD/MM/YYYY
                "2000-02-29",  # Century leap year (divisible by 400)
                20240229,      # Valid leap year integer
                "2023-02-29",  # Non-leap year -> invalid -> NaT
                "29/02/2023",  # Non-leap year -> invalid -> NaT
                20230229,      # Non-leap year integer -> invalid -> NaT
                "1900-02-29",  # Century non-leap year (divisible by 100 but not 400) -> NaT
            ]
        })

        res = standardize_dates(df)

        # Valid leap dates
        assert res.iloc[0]["entry_date"] == pd.Timestamp("2024-02-29")
        assert res.iloc[1]["entry_date"] == pd.Timestamp("2024-02-29")
        assert res.iloc[2]["entry_date"] == pd.Timestamp("2000-02-29")
        assert res.iloc[3]["entry_date"] == pd.Timestamp("2024-02-29")

        # Invalid non-leap dates coerced to NaT
        assert pd.isna(res.iloc[4]["entry_date"])
        assert pd.isna(res.iloc[5]["entry_date"])
        assert pd.isna(res.iloc[6]["entry_date"])
        assert pd.isna(res.iloc[7]["entry_date"])

    def test_date_invalid_and_missing_values(self):
        """Calendar overflows, corrupt strings, and null representations convert to pd.NaT."""
        df = pd.DataFrame({
            "entry_date": [
                "2025-02-30",   # Non-existent calendar day
                "2025-04-31",   # April has only 30 days
                "32/01/2025",   # Invalid day
                "2025-13-40",   # Invalid month and day
                "99/99/9999",   # Impossible date
                "invalid_date", # Corrupted text
                "N/A",
                "TBD",
                None,
                np.nan,
                "",
                "   ",
            ]
        })

        res = standardize_dates(df)

        assert len(res) == 12
        for val in res["entry_date"]:
            assert pd.isna(val)

    def test_date_dayfirst_flexibility_behavior(self):
        """Document behavior where dayfirst=True resolves YYYY-DD-MM when DD > 12."""
        df = pd.DataFrame({
            "entry_date": ["2025-13-01"]  # 13 is day, 01 is month -> Jan 13, 2025
        })
        res = standardize_dates(df)
        assert res.iloc[0]["entry_date"] == pd.Timestamp("2025-01-13")

    def test_date_immutability_and_preservation(self):
        """Original DataFrame is not mutated; unrelated columns and row order are preserved."""
        df = pd.DataFrame({
            "entry_date": ["2025-04-01", "2025-04-02"],
            "amount": [1500.0, 2500.0],
            "narration": ["Payment 1", "Payment 2"],
        })
        orig_copy = df.copy(deep=True)

        res = standardize_dates(df)

        # Non-mutation assertion
        assert df.equals(orig_copy)
        # Column preservation assertion
        assert list(res.columns) == ["entry_date", "amount", "narration"]
        assert list(res["amount"]) == [1500.0, 2500.0]
        assert list(res["narration"]) == ["Payment 1", "Payment 2"]

    def test_date_missing_column_raises(self):
        """Missing required 'entry_date' column raises ValueError."""
        df = pd.DataFrame({"txn_date": ["2025-04-01"]})
        with pytest.raises(ValueError, match="missing required column: 'entry_date'"):
            standardize_dates(df)

    def test_date_invalid_type_raises(self):
        """Non-DataFrame input raises TypeError."""
        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            standardize_dates("2025-04-01")


# =============================================================================
# 2. CURRENCY NOTATION & AMOUNT STANDARDIZATION (standardize_amounts)
# =============================================================================

class TestAmountStandardizerQA:
    """Rigorous QA tests for Function 7: standardize_amounts."""

    def test_amount_indian_currency_notation(self):
        """Indian numbering commas (Lakhs, Crores) and ₹ symbol parse to exact positive floats."""
        df = pd.DataFrame({
            "amount": [
                "₹1,00,000.50",       # 1 Lakh with paise
                "₹ 10,50,000.00",     # 10.5 Lakhs with space
                "1,00,00,000",        # 1 Crore without symbol
                " ₹  5,43,210.75 ",   # Spaced symbol and padding
                "12,34,567.89",       # Mixed Indian grouping
                "1,234,567.89",       # Western million grouping
            ]
        })

        res = standardize_amounts(df)

        assert pd.api.types.is_float_dtype(res["amount"])
        assert res.iloc[0]["amount"] == 100000.50
        assert res.iloc[0]["currency"] == "INR"

        assert res.iloc[1]["amount"] == 1050000.00
        assert res.iloc[1]["currency"] == "INR"

        assert res.iloc[2]["amount"] == 10000000.00
        assert res.iloc[2]["currency"] == "INR"

        assert res.iloc[3]["amount"] == 543210.75
        assert res.iloc[3]["currency"] == "INR"

        assert res.iloc[4]["amount"] == 1234567.89
        assert res.iloc[5]["amount"] == 1234567.89

    def test_amount_negative_amounts(self):
        """Negative signs yield non-negative magnitude and infer 'Dr' if debit_credit is unassigned."""
        df = pd.DataFrame({
            "amount": [
                "-1200.00",
                -1200.00,
                -5000,
                "-₹1,00,000",
                "- 25,000.50",
            ]
        })

        res = standardize_amounts(df)

        assert res.iloc[0]["amount"] == 1200.00
        assert res.iloc[0]["debit_credit"] == "Dr"

        assert res.iloc[1]["amount"] == 1200.00
        assert res.iloc[1]["debit_credit"] == "Dr"

        assert res.iloc[2]["amount"] == 5000.00
        assert res.iloc[2]["debit_credit"] == "Dr"

        assert res.iloc[3]["amount"] == 100000.00
        assert res.iloc[3]["debit_credit"] == "Dr"
        assert res.iloc[3]["currency"] == "INR"

        assert res.iloc[4]["amount"] == 25000.50
        assert res.iloc[4]["debit_credit"] == "Dr"

    def test_amount_parentheses_notation(self):
        """Accounting parentheses indicate outflows (Dr) and parse to positive magnitude."""
        df = pd.DataFrame({
            "amount": [
                "(1200.00)",
                "(₹1,00,000.50)",
                "( 45,000 )",
                "(0.00)",
            ]
        })

        res = standardize_amounts(df)

        assert res.iloc[0]["amount"] == 1200.00
        assert res.iloc[0]["debit_credit"] == "Dr"

        assert res.iloc[1]["amount"] == 100000.50
        assert res.iloc[1]["debit_credit"] == "Dr"
        assert res.iloc[1]["currency"] == "INR"

        assert res.iloc[2]["amount"] == 45000.00
        assert res.iloc[2]["debit_credit"] == "Dr"

        assert res.iloc[3]["amount"] == 0.00

    def test_amount_dr_cr_precedence(self):
        """Explicit Dr/Cr directional metadata strictly overrides raw sign or parentheses."""
        df = pd.DataFrame({
            "amount": [
                -1200.00,     # Negative sign with explicit 'Cr' -> explicit Cr overrides negative
                "-1200.00",   # Negative string with explicit 'Cr'
                "(1200.00)",  # Parentheses with explicit 'Credit'
                1200.00,      # Positive amount with explicit 'Dr'
                "(500.00)",   # Parentheses with casing variation 'credit'
                1500.00,      # Positive amount with variation 'Debit'
                2500.00,      # Positive amount with abbreviation 'd'
                3500.00,      # Positive amount with abbreviation 'c'
                500.00,       # Positive amount with no direction -> None
                -500.00,      # Negative amount with no direction -> fallback 'Dr'
            ],
            "debit_credit": [
                "Cr",
                "Cr",
                "Credit",
                "Dr",
                "credit",
                "Debit",
                "d",
                "c",
                None,
                None,
            ],
        })

        res = standardize_amounts(df)

        # Magnitudes must all be non-negative
        for amt in res["amount"]:
            assert amt >= 0.0

        # Dr/Cr resolutions
        assert res.iloc[0]["debit_credit"] == "Cr"  # Explicit Cr preserved despite negative sign
        assert res.iloc[1]["debit_credit"] == "Cr"  # Explicit Cr preserved despite negative string
        assert res.iloc[2]["debit_credit"] == "Cr"  # 'Credit' normalized to 'Cr'
        assert res.iloc[3]["debit_credit"] == "Dr"  # Explicit Dr preserved on positive amount
        assert res.iloc[4]["debit_credit"] == "Cr"  # 'credit' normalized to 'Cr'
        assert res.iloc[5]["debit_credit"] == "Dr"  # 'Debit' normalized to 'Dr'
        assert res.iloc[6]["debit_credit"] == "Dr"  # 'd' normalized to 'Dr'
        assert res.iloc[7]["debit_credit"] == "Cr"  # 'c' normalized to 'Cr'
        assert res.iloc[8]["debit_credit"] is None  # Positive without metadata stays None
        assert res.iloc[9]["debit_credit"] == "Dr"  # Negative without metadata falls back to 'Dr'

    def test_amount_foreign_currencies_and_defaults(self):
        """Foreign currency symbols ($ € £) map correctly; unstated currency defaults to INR."""
        df = pd.DataFrame({
            "amount": [
                "$1,500.50",
                "€ 2,500.00",
                "£ 3,500.00",
                "5,000.00",
            ],
            "currency": [None, None, None, "USD"],  # Row 3 has explicit USD in currency column
        })

        res = standardize_amounts(df)

        assert res.iloc[0]["amount"] == 1500.50
        assert res.iloc[0]["currency"] == "USD"

        assert res.iloc[1]["amount"] == 2500.00
        assert res.iloc[1]["currency"] == "EUR"

        assert res.iloc[2]["amount"] == 3500.00
        assert res.iloc[2]["currency"] == "GBP"

        # Explicit existing currency column takes priority over default
        assert res.iloc[3]["amount"] == 5000.00
        assert res.iloc[3]["currency"] == "USD"

    def test_amount_zero_and_missing_values(self):
        """Genuine zeros are preserved; unparseable values become np.nan without fabricating zeros."""
        df = pd.DataFrame({
            "amount": [
                0,
                0.0,
                "0",
                "₹0.00",
                None,
                np.nan,
                "",
                "   ",
                "INVALID_AMT",
                "N/A",
            ]
        })

        res = standardize_amounts(df)

        # Zeros must be preserved as 0.0
        assert res.iloc[0]["amount"] == 0.0
        assert res.iloc[1]["amount"] == 0.0
        assert res.iloc[2]["amount"] == 0.0
        assert res.iloc[3]["amount"] == 0.0

        # Missing and corrupted values must be np.nan (never converted to 0)
        assert pd.isna(res.iloc[4]["amount"])
        assert pd.isna(res.iloc[5]["amount"])
        assert pd.isna(res.iloc[6]["amount"])
        assert pd.isna(res.iloc[7]["amount"])
        assert pd.isna(res.iloc[8]["amount"])
        assert pd.isna(res.iloc[9]["amount"])

    def test_amount_non_mutation_and_validation(self):
        """Original DataFrame is not mutated; validation checks guard input types."""
        df = pd.DataFrame({
            "amount": ["₹25,000.00", "(5,000)"],
            "narration": ["Invoice 1", "Credit Note 1"],
        })
        orig_copy = df.copy(deep=True)

        res = standardize_amounts(df)

        assert df.equals(orig_copy)
        assert list(res["narration"]) == ["Invoice 1", "Credit Note 1"]

        # Missing required column
        with pytest.raises(ValueError, match="missing required column: 'amount'"):
            standardize_amounts(pd.DataFrame({"net_val": [100]}))

        # Invalid type
        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            standardize_amounts({"amount": [100]})


# =============================================================================
# 3. ACCOUNT NAME NORMALIZATION (normalize_account_names)
# =============================================================================

class TestAccountNormalizerQA:
    """Rigorous QA tests for Function 8: normalize_account_names."""

    def test_account_trimming_and_casing(self):
        """Whitespace, tabs, newlines, quotes, and non-breaking spaces are trimmed and uppercased."""
        df = pd.DataFrame({
            "account_head": [
                "  State Bank of India  ",
                "HDFC\t\tBank",
                "ICICI   Bank   Limited",
                "ABC\u00a0CORP",               # Non-breaking space
                '"Reliance Industries"',        # Double quotes
                "'Tata Consultancy Services'",  # Single quotes
                "punjab national bank",         # Lowercase
            ]
        })

        res = normalize_account_names(df)

        expected = [
            "STATE BANK OF INDIA",
            "HDFC BANK",
            "ICICI BANK LIMITED",
            "ABC CORP",
            "RELIANCE INDUSTRIES",
            "TATA CONSULTANCY SERVICES",
            "PUNJAB NATIONAL BANK",
        ]
        assert list(res["account_head"]) == expected

    def test_account_legal_suffixes_preservation(self):
        """Legal entity descriptors are strictly preserved; abbreviations dots are normalized."""
        df = pd.DataFrame({
            "account_head": [
                "INFOSYS LIMITED",
                "INFOSYS LTD.",
                "TATA CONSULTANCY SERVICES PVT. LTD.",
                "ACME CORP.",
                "GLOBAL TECH INC.",
                "BHARAT PETROLEUM CO.",
                "ABC TECHNOLOGIES",
                "DELTA ENTERPRISES",
                "XYZ SOLUTIONS",
                "OMEGA LLC",
                "ALPHA LLP",
                "BRITISH AIRWAYS PLC",
                "WIPRO.",  # Trailing period
            ]
        })

        res = normalize_account_names(df)

        expected = [
            "INFOSYS LIMITED",
            "INFOSYS LTD",
            "TATA CONSULTANCY SERVICES PVT LTD",
            "ACME CORP",
            "GLOBAL TECH INC",
            "BHARAT PETROLEUM CO",
            "ABC TECHNOLOGIES",
            "DELTA ENTERPRISES",
            "XYZ SOLUTIONS",
            "OMEGA LLC",
            "ALPHA LLP",
            "BRITISH AIRWAYS PLC",
            "WIPRO",
        ]
        assert list(res["account_head"]) == expected

        # Entity distinctness: 'ABC LTD' and 'ABC LIMITED' must remain separate strings
        df_distinct = pd.DataFrame({"account_head": ["ABC LTD", "ABC LIMITED"]})
        res_distinct = normalize_account_names(df_distinct)
        assert res_distinct.iloc[0]["account_head"] != res_distinct.iloc[1]["account_head"]

    def test_account_branch_code_preservation(self):
        """Branch designations, branch numbers, and hyphenated names are not stripped or merged."""
        df = pd.DataFrame({
            "account_head": [
                "STATE BANK OF INDIA - MUMBAI MAIN",
                "STATE BANK OF INDIA - DELHI CANTONMENT",
                "HDFC Bank - Branch 0142",
                "ICICI Bank - Branch 008",
                "A-One Logistics",
                "Indo-Asian Enterprises",
                "KOTAK   -   BANK",
            ]
        })

        res = normalize_account_names(df)

        expected = [
            "STATE BANK OF INDIA - MUMBAI MAIN",
            "STATE BANK OF INDIA - DELHI CANTONMENT",
            "HDFC BANK - BRANCH 0142",
            "ICICI BANK - BRANCH 008",
            "A-ONE LOGISTICS",
            "INDO-ASIAN ENTERPRISES",
            "KOTAK - BANK",
        ]
        assert list(res["account_head"]) == expected

        # Verify distinct branch locations are not collapsed
        assert res.iloc[0]["account_head"] != res.iloc[1]["account_head"]
        assert res.iloc[2]["account_head"] != res.iloc[3]["account_head"]

    def test_account_ampersand_spacing(self):
        """Ampersands are spaced consistently and NEVER transformed to 'AND'."""
        df = pd.DataFrame({
            "account_head": [
                "LARSEN&TOUBRO",
                "LARSEN  &  TOUBRO",
                "L&T",
                "L AND T",
                "ERNST & YOUNG",
            ]
        })

        res = normalize_account_names(df)

        assert res.iloc[0]["account_head"] == "LARSEN & TOUBRO"
        assert res.iloc[1]["account_head"] == "LARSEN & TOUBRO"
        assert res.iloc[2]["account_head"] == "L & T"
        assert res.iloc[3]["account_head"] == "L AND T"
        # 'L & T' and 'L AND T' must remain distinct
        assert res.iloc[2]["account_head"] != res.iloc[3]["account_head"]
        assert res.iloc[4]["account_head"] == "ERNST & YOUNG"

    def test_account_target_columns_and_immutability(self):
        """Normalization operates strictly on target columns and leaves other columns intact."""
        df = pd.DataFrame({
            "account_head": ["  bank account  "],
            "counterparty_name": ["  abc pvt. ltd.  "],
            "account_group": ["  current assets  "],
            "narration": ["  Invoice paid via RTGS  "],  # Unrelated column
            "reference_no": ["ref-123"],
            "numeric_code": [12345],
        })
        orig_copy = df.copy(deep=True)

        res = normalize_account_names(df)

        # Target columns normalized
        assert res.iloc[0]["account_head"] == "BANK ACCOUNT"
        assert res.iloc[0]["counterparty_name"] == "ABC PVT LTD"
        assert res.iloc[0]["account_group"] == "CURRENT ASSETS"

        # Non-target columns completely untouched
        assert res.iloc[0]["narration"] == "  Invoice paid via RTGS  "
        assert res.iloc[0]["reference_no"] == "ref-123"
        assert res.iloc[0]["numeric_code"] == 12345

        # Non-mutation of original DataFrame
        assert df.equals(orig_copy)

    def test_account_idempotency(self):
        """Applying normalization twice produces identical results: f(f(x)) == f(x)."""
        df = pd.DataFrame({
            "account_head": [
                "  TATA MOTORS LIMITED  ",
                "Reliance Industries Ltd.",
                "Infosys Pvt. Ltd.",
                "State Bank of India - Mumbai Branch",
                "HDFC Bank - Branch 101",
                "Larsen & Toubro Ltd.",
                "Larsen&Toubro",
                "A-One Enterprises",
                None,
                101.0,
            ]
        })

        pass1 = normalize_account_names(df)
        pass2 = normalize_account_names(pass1)

        assert pass1.equals(pass2)


# =============================================================================
# 4. SCHEMA VALIDATION (validate_schema)
# =============================================================================

class TestSchemaValidatorQA:
    """Rigorous QA tests for Function 9: validate_schema."""

    def test_schema_required_columns(self):
        """Validates that all 5 canonical required columns are strictly checked."""
        base_df = _build_valid_canonical_df()

        # Fully valid case
        is_valid, errors = validate_schema(base_df)
        assert is_valid is True
        assert errors == []

        # Missing each required column individually
        for req_col in REQUIRED_CANONICAL_COLUMNS:
            df_missing = base_df.drop(columns=[req_col])
            is_val, errs = validate_schema(df_missing)
            assert is_val is False
            assert any(f"Missing required column: '{req_col}'" in e for e in errs)

        # Missing multiple required columns
        df_missing_multi = base_df.drop(columns=["amount", "entry_date"])
        is_val, errs = validate_schema(df_missing_multi)
        assert is_val is False
        assert len(errs) == 2

    def test_schema_optional_columns_behavior(self):
        """Absence or presence of optional canonical columns does not compromise validation."""
        base_df = _build_valid_canonical_df()

        # Only the bare required columns
        df_bare = base_df[REQUIRED_CANONICAL_COLUMNS]
        is_valid, errors = validate_schema(df_bare)
        assert is_valid is True
        assert errors == []

        # Optional columns populated with nulls
        df_with_null_opts = base_df.copy()
        df_with_null_opts["narration"] = [None] * len(df_with_null_opts)
        df_with_null_opts["reference_no"] = [np.nan] * len(df_with_null_opts)
        is_valid, errors = validate_schema(df_with_null_opts)
        assert is_valid is True
        assert errors == []

    def test_schema_extra_columns_allowed(self):
        """Extra domain/unmapped columns are permitted and do not cause rejection."""
        df = _build_valid_canonical_df()
        df["cost_center"] = ["CC-01", "CC-02", "CC-01", "CC-03"]
        df["auditor_notes"] = ["Checked", "Pending", "Checked", "Verified"]
        df["gstin"] = ["27AAAAA0000A1Z5", None, None, "29AAAAA0000A1Z5"]

        is_valid, errors = validate_schema(df)
        assert is_valid is True
        assert errors == []

    def test_schema_duplicate_columns(self):
        """Duplicate column names are detected and reported before downstream execution."""
        # Create a DataFrame with duplicate columns
        df_dup = pd.DataFrame(
            [[1, pd.Timestamp("2025-04-01"), "SALES", 5000.0, "Cr", 5000.0]],
            columns=["transaction_id", "entry_date", "account_head", "amount", "debit_credit", "amount"]
        )

        is_valid, errors = validate_schema(df_dup)
        assert is_valid is False
        assert any("Duplicate column names detected" in e for e in errors)
        assert any("amount" in e for e in errors)

    def test_schema_return_type_and_invariants(self):
        """validate_schema return type is strictly a tuple[bool, list[str]]."""
        valid_df = _build_valid_canonical_df()
        ret_valid = validate_schema(valid_df)

        assert isinstance(ret_valid, tuple)
        assert len(ret_valid) == 2
        assert isinstance(ret_valid[0], bool)
        assert isinstance(ret_valid[1], list)
        assert ret_valid[0] is True
        assert ret_valid[1] == []

        invalid_df = valid_df.drop(columns=["amount"])
        ret_invalid = validate_schema(invalid_df)

        assert isinstance(ret_invalid, tuple)
        assert len(ret_invalid) == 2
        assert isinstance(ret_invalid[0], bool)
        assert isinstance(ret_invalid[1], list)
        assert ret_invalid[0] is False
        assert len(ret_invalid[1]) > 0
        for err in ret_invalid[1]:
            assert isinstance(err, str)

    def test_schema_data_type_validation(self):
        """Validates typing requirements for amount, entry_date, and debit_credit."""
        base_df = _build_valid_canonical_df()

        # 1. Non-numeric amount
        df_bad_amt = base_df.copy()
        df_bad_amt["amount"] = ["25000.0", "50000.0", "75000.0", "100000.0"]  # string dtype
        is_val, errs = validate_schema(df_bad_amt)
        assert is_val is False
        assert any("Column 'amount' has non-numeric dtype" in e for e in errs)

        # 2. Non-datetime entry_date
        df_bad_date = base_df.copy()
        df_bad_date["entry_date"] = ["2025-04-01", "2025-04-02", "2025-04-03", "2025-04-04"]  # object dtype
        is_val, errs = validate_schema(df_bad_date)
        assert is_val is False
        assert any("Column 'entry_date' has invalid dtype" in e for e in errs)

        # 3. Invalid debit_credit values
        df_bad_dc = base_df.copy()
        df_bad_dc["debit_credit"] = ["Dr", "Cr", "Debit", "UNKNOWN"]
        is_val, errs = validate_schema(df_bad_dc)
        assert is_val is False
        assert any("Column 'debit_credit' contains invalid directional values" in e for e in errs)

    def test_schema_empty_dataframe_behavior(self):
        """Empty DataFrames (0 rows or 0 cols) produce specific, actionable error messages."""
        # Completely empty
        is_val, errs = validate_schema(pd.DataFrame())
        assert is_val is False
        assert "completely empty (0 rows, 0 columns)" in errs[0]

        # Empty with required columns
        is_val, errs = validate_schema(pd.DataFrame(columns=REQUIRED_CANONICAL_COLUMNS))
        assert is_val is False
        assert "0 records" in errs[0]

    def test_schema_non_mutation_and_type_check(self):
        """validate_schema does not mutate input and enforces DataFrame type."""
        df = _build_valid_canonical_df()
        orig = df.copy(deep=True)

        validate_schema(df)
        assert df.equals(orig)

        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            validate_schema([{"transaction_id": "TX1"}])


# =============================================================================
# 5. INGESTION REPORT (generate_ingestion_report)
# =============================================================================

class TestIngestionReporterQA:
    """Rigorous QA tests for Function 10: generate_ingestion_report."""

    def test_ingestion_report_mathematical_total_rows_and_columns(self):
        """total_rows and total_columns strictly equal len(df) and len(df.columns)."""
        for n_rows in [1, 5, 25]:
            df = _build_valid_canonical_df(n_rows=n_rows)
            report = generate_ingestion_report(df)

            assert report["total_rows"] == len(df)
            assert report["total_rows"] == n_rows
            assert report["total_columns"] == len(df.columns)
            assert report["total_columns"] == 8

        # Empty DataFrame with columns
        df_empty = pd.DataFrame(columns=["a", "b", "c"])
        rep_empty = generate_ingestion_report(df_empty)
        assert rep_empty["total_rows"] == 0
        assert rep_empty["total_columns"] == 3

    def test_ingestion_report_mathematical_date_range(self):
        """date_range min and max strictly match valid entry_date min and max values."""
        dates = pd.to_datetime(["2025-06-15", "2025-01-01", "2025-12-31", pd.NaT])
        df = pd.DataFrame({
            "transaction_id": ["T1", "T2", "T3", "T4"],
            "entry_date": dates,
            "amount": [10, 20, 30, 40],
        })

        report = generate_ingestion_report(df)

        expected_min = df["entry_date"].dropna().min().strftime("%Y-%m-%d")
        expected_max = df["entry_date"].dropna().max().strftime("%Y-%m-%d")

        assert report["date_range"]["min"] == expected_min
        assert report["date_range"]["max"] == expected_max
        assert report["date_range"]["min"] == "2025-01-01"
        assert report["date_range"]["max"] == "2025-12-31"

        # When all dates are NaT
        df_all_nat = pd.DataFrame({"entry_date": [pd.NaT, pd.NaT]})
        rep_nat = generate_ingestion_report(df_all_nat)
        assert rep_nat["date_range"] == {"min": None, "max": None}

        # When entry_date column is absent
        df_no_date = pd.DataFrame({"amount": [100.0]})
        rep_no_date = generate_ingestion_report(df_no_date)
        assert rep_no_date["date_range"] == {"min": None, "max": None}

    def test_ingestion_report_mathematical_missing_values(self):
        """Missing values per column and table-wide sum match pandas isna() exactly."""
        df = pd.DataFrame({
            "transaction_id": ["T1", "T2", None, "T4", "T5"],
            "entry_date": pd.to_datetime(["2025-04-01", None, "2025-04-03", None, "2025-04-05"]),
            "account_head": ["CASH", None, "BANK", None, "SALES"],
            "amount": [100.0, 200.0, np.nan, 400.0, np.nan],
            "debit_credit": ["Dr", "Cr", "Dr", None, "Cr"],
            "counterparty_name": [None, None, None, None, None],
        })

        report = generate_ingestion_report(df)
        missing_dict = report["missing_values"]

        # Per-column verification
        for col in df.columns:
            expected_nulls = int(df[col].isna().sum())
            assert missing_dict[col] == expected_nulls

        # Mathematical sum identity
        total_missing_in_report = sum(missing_dict.values())
        total_missing_in_df = int(df.isna().sum().sum())
        assert total_missing_in_report == total_missing_in_df
        assert total_missing_in_report == 1 + 2 + 2 + 2 + 1 + 5  # 13

    def test_ingestion_report_mathematical_duplicates(self):
        """Duplicate transaction IDs count, unique list, and length match pandas duplicated()."""
        df = pd.DataFrame({
            "transaction_id": ["TX101", "TX102", "TX102", "TX103", "TX103", "TX103", "TX104"],
            "amount": [10, 20, 20, 30, 30, 30, 40],
        })

        report = generate_ingestion_report(df)
        dupe_report = report["duplicate_transaction_ids"]

        # Total rows affected by duplication
        expected_dupe_rows = int(df["transaction_id"].duplicated(keep=False).sum())
        assert dupe_report["count"] == expected_dupe_rows
        assert dupe_report["count"] == 5  # TX102 (2) + TX103 (3)

        # Unique duplicate IDs
        id_counts = df["transaction_id"].value_counts()
        expected_unique_dupes = sorted(id_counts[id_counts > 1].index.tolist())
        assert sorted(dupe_report["unique_duplicate_ids"]) == expected_unique_dupes
        assert dupe_report["unique_duplicate_ids"] == ["TX102", "TX103"]

        # Unique duplicate count
        assert dupe_report["unique_duplicate_id_count"] == len(expected_unique_dupes)
        assert dupe_report["unique_duplicate_id_count"] == 2

        # Case with zero duplicates
        df_no_dupes = pd.DataFrame({"transaction_id": ["A", "B", "C"]})
        rep_no_dupes = generate_ingestion_report(df_no_dupes)
        assert rep_no_dupes["duplicate_transaction_ids"]["count"] == 0
        assert rep_no_dupes["duplicate_transaction_ids"]["unique_duplicate_ids"] == []
        assert rep_no_dupes["duplicate_transaction_ids"]["unique_duplicate_id_count"] == 0

    def test_ingestion_report_invalid_records_mathematics(self):
        """invalid_records count matches rows missing at least one core canonical field."""
        core_cols = ["transaction_id", "entry_date", "account_head", "amount", "debit_credit"]
        df = pd.DataFrame({
            "transaction_id": ["T1", "T2", "T3", None, "T5"],
            "entry_date": pd.to_datetime(["2025-04-01", None, "2025-04-03", "2025-04-04", None]),
            "account_head": ["CASH", "BANK", None, "SALES", "RENT"],
            "amount": [100.0, None, 300.0, 400.0, 500.0],
            "debit_credit": ["Dr", "Cr", "Dr", "Cr", "Dr"],
            "optional_col": [None, None, None, None, None],
        })

        report = generate_ingestion_report(df)
        invalid_rep = report["invalid_records"]

        # Mathematical verification: any(isna) across core columns
        core_present = [c for c in core_cols if c in df.columns]
        expected_invalid_count = int(df[core_present].isna().any(axis=1).sum())
        assert invalid_rep["count"] == expected_invalid_count
        assert invalid_rep["count"] == 4  # Rows 1, 2, 3, 4 are missing at least one core field

        # Verification of detail counters
        for col in core_present:
            assert invalid_rep["details"][f"missing_{col}"] == int(df[col].isna().sum())

    def test_ingestion_report_source_information(self):
        """source_files list extracts sorted unique non-empty source file names."""
        df = pd.DataFrame({
            "source_file": ["ledger_b.xlsx", "ledger_a.xlsx", "ledger_b.xlsx", None, "", "   "],
            "amount": [10, 20, 30, 40, 50, 60],
        })

        report = generate_ingestion_report(df)
        src_info = report["source_information"]

        assert src_info["source_files"] == ["ledger_a.xlsx", "ledger_b.xlsx"]
        assert src_info["total_source_files"] == 2

        # Absence of source_file column
        df_no_src = pd.DataFrame({"amount": [100]})
        rep_no_src = generate_ingestion_report(df_no_src)
        assert rep_no_src["source_information"]["source_files"] == []
        assert rep_no_src["source_information"]["total_source_files"] == 0

    def test_ingestion_report_json_serializability_and_non_mutation(self):
        """Report serializes to standard RFC 8259 JSON and does not mutate input."""
        df = _build_valid_canonical_df()
        orig = df.copy(deep=True)

        report = generate_ingestion_report(df)

        # JSON serializability assertion
        json_str = json.dumps(report)
        assert isinstance(json_str, str)
        deserialized = json.loads(json_str)
        assert deserialized["total_rows"] == len(df)
        assert deserialized["total_columns"] == len(df.columns)

        # Non-mutation assertion
        assert df.equals(orig)

        # TypeError on non-DataFrame
        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            generate_ingestion_report("not a dataframe")


# =============================================================================
# 6. END-TO-END PIPELINE INTEGRATION (Functions 6 -> 7 -> 8 -> 9 -> 10)
# =============================================================================

class TestPipelineIntegrationQA:
    """Full chained execution of Functions 6–10 mimicking the production ingestion gateway."""

    def test_full_normalization_validation_report_pipeline(self):
        """
        Verify raw mixed DataFrame transforms through:
        standardize_dates -> standardize_amounts -> normalize_account_names -> validate_schema -> generate_ingestion_report
        """
        raw_df = pd.DataFrame({
            "transaction_id": ["TX101", "TX102", "TX103", "TX104", "TX104"],  # Contains duplicate TX104
            "entry_date": ["15/08/2025", "2025-04-01T10:00:00", 20240229, "01-05-2025", "01-05-2025"],
            "account_head": [
                "  State Bank of India - Mumbai  ",
                "HDFC BANK LTD.",
                "Larsen & Toubro Ltd.",
                "Infosys Technologies Pvt. Ltd.",
                "Infosys Technologies Pvt. Ltd.",
            ],
            "amount": [
                "₹1,00,000.50",
                "(25,000.00)",
                "-50,000",
                "1,50,000.00",
                "1,50,000.00",
            ],
            "debit_credit": ["Dr", None, "Cr", "Debit", "Debit"],  # Row 2 has explicit 'Cr' with negative amount
            "counterparty_name": [
                "TATA MOTORS LIMITED",
                "RELIANCE IND. LTD.",
                "ACME CORP.",
                "ABC TECHNOLOGIES",
                "ABC TECHNOLOGIES",
            ],
            "source_file": ["q1_audit.xlsx"] * 5,
        })

        # Step 1: Standardize Dates (Function 6)
        df_dates = standardize_dates(raw_df)
        assert pd.api.types.is_datetime64_any_dtype(df_dates["entry_date"])
        assert df_dates.iloc[0]["entry_date"] == pd.Timestamp("2025-08-15")
        assert df_dates.iloc[1]["entry_date"] == pd.Timestamp("2025-04-01")
        assert df_dates.iloc[2]["entry_date"] == pd.Timestamp("2024-02-29")  # Leap year
        assert df_dates.iloc[3]["entry_date"] == pd.Timestamp("2025-05-01")

        # Step 2: Standardize Amounts (Function 7)
        df_amts = standardize_amounts(df_dates)
        assert pd.api.types.is_float_dtype(df_amts["amount"])
        assert df_amts.iloc[0]["amount"] == 100000.50
        assert df_amts.iloc[0]["currency"] == "INR"
        assert df_amts.iloc[1]["amount"] == 25000.00
        assert df_amts.iloc[1]["debit_credit"] == "Dr"  # Parentheses inferred Dr
        assert df_amts.iloc[2]["amount"] == 50000.00
        assert df_amts.iloc[2]["debit_credit"] == "Cr"  # Explicit Cr preserved over negative sign
        assert df_amts.iloc[3]["amount"] == 150000.00
        assert df_amts.iloc[3]["debit_credit"] == "Dr"  # 'Debit' normalized to 'Dr'

        # Step 3: Normalize Account Names (Function 8)
        df_norm = normalize_account_names(df_amts)
        assert df_norm.iloc[0]["account_head"] == "STATE BANK OF INDIA - MUMBAI"
        assert df_norm.iloc[1]["account_head"] == "HDFC BANK LTD"
        assert df_norm.iloc[2]["account_head"] == "LARSEN & TOUBRO LTD"
        assert df_norm.iloc[3]["account_head"] == "INFOSYS TECHNOLOGIES PVT LTD"
        assert df_norm.iloc[1]["counterparty_name"] == "RELIANCE IND. LTD"

        # Step 4: Validate Schema (Function 9)
        is_valid, errors = validate_schema(df_norm)
        assert is_valid is True, f"Schema validation failed with errors: {errors}"
        assert errors == []

        # Step 5: Generate Ingestion Report (Function 10)
        report = generate_ingestion_report(df_norm)
        assert report["total_rows"] == 5
        assert report["total_columns"] == 8
        assert report["date_range"] == {"min": "2024-02-29", "max": "2025-08-15"}
        assert report["duplicate_transaction_ids"]["count"] == 2
        assert report["duplicate_transaction_ids"]["unique_duplicate_ids"] == ["TX104"]
        assert report["duplicate_transaction_ids"]["unique_duplicate_id_count"] == 1
        assert report["invalid_records"]["count"] == 0
        assert report["source_information"]["source_files"] == ["q1_audit.xlsx"]

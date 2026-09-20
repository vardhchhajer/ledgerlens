# AI-Powered Financial Audit Anomaly Detection Platform

This is an audit-planning tool for Chartered Accountants. It ingests ledger data, produces explainable review signals, ranks transactions by composite risk, and lets an auditor inspect the supporting evidence. A signal is not a conclusion of fraud, error, or misconduct.

## What is implemented

- CSV, `.xlsx`, legacy `.xls`, and Tally XML ingestion with canonical mapping and validation.
- Duplicate-pattern, Benford, and Isolation Forest review signals.
- SHAP feature contributions and review-safe natural-language explanations.
- Composite risk tiers: HIGH (at least 0.70), MEDIUM (0.40–0.69), and LOW (below 0.40). The current risk engine is highest-signal-led with a secondary-confirmation boost; it is not a hard-coded detector percentage split.
- Ranked, filterable worklist and per-transaction drill-down through FastAPI and the Next.js review console.
- Supplemental round-trip, posting-delay, GST-consistency, and month-end-spike rules. They remain neutral when their source fields are unavailable.
- Account and counterparty risk roll-ups built from recorded detector signals, plus a data-coverage report that makes unavailable audit context explicit.
- Session-scoped investigations with reviewer status, notes, and an append-only in-memory activity trail.
- ERP-agnostic export preparation: conservative SELECT-only query validation, header-mapping suggestions, and export-query templates. The platform does not connect to an ERP, execute source queries, or store database credentials.

## Run locally

Use Python 3.10 or later. From this project directory:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

For local email sign-in, set these environment variables in the terminal that starts the API (use a Gmail app password, never an ordinary Gmail password):

```powershell
$env:LEDGERLENS_SMTP_EMAIL = "ledgerlens@vardh.me"
$env:LEDGERLENS_SMTP_PASSWORD = "your-gmail-app-password"
$env:LEDGERLENS_AUTH_REQUIRED = "true"
uvicorn backend.app.main:app --reload
```

Use `LEDGERLENS_COOKIE_SECURE=true` behind HTTPS. The local in-memory user and session store is reset whenever the API restarts.

In a second terminal, start the replacement frontend from the sibling `financial-audit-platform` folder:

```powershell
cd ..\financial-audit-platform
pnpm install
pnpm dev
```

The API documentation is at `http://127.0.0.1:8000/docs`; the review console opens at `http://localhost:3000`. The frontend proxies `/api` calls to `http://127.0.0.1:8000` by default. Set `AUDIT_API_URL` to point it at another API host before starting Next.js when needed.

## Try the demo

Upload `samples/audit_demo_check.csv` in the review console, then select a worklist transaction to view source fields, detector scores/evidence, risk score, and explanation. The sample intentionally contains review patterns so the workflow can be demonstrated; it is synthetic and not accounting advice.

## API workflow

1. `POST /api/upload` with multipart field `file`.
2. `POST /api/analyze/{session_id}` to run the analysis.
3. `GET /api/results/{session_id}/summary` for dashboard metrics.
4. `GET /api/results/{session_id}?ranked=true&risk_tier=HIGH&account_head=...` for the ranked worklist.
5. `GET /api/transactions/{session_id}/{transaction_id}` for drill-down evidence.

Advanced audit endpoints:

1. `GET /api/analytics/{session_id}/accounts`, `/counterparties`, and `/data-quality` for transparent review roll-ups and coverage.
2. `GET`, `PUT`, and `POST /api/investigations/{session_id}/{transaction_id}` for investigation status and notes.
3. `POST /api/data-sources/query/validate`, `/mapping/suggest`, and `/query/template` for non-executing export preparation.

The pre-existing compatible paths (`/api/analysis/{session_id}`, `/api/summary/{session_id}`, and `/api/status/{session_id}`) remain available.

## Verification

```powershell
python -m pytest -q
```

The suite covers ingestion, canonicalization, detector behavior, SHAP guardrails, session isolation, API lifecycle, and end-to-end integrity. The product integration tests additionally verify the demo file, the dashboard-facing API aliases, ranked worklist ordering, and drill-down evidence.

## Limits and audit use

The in-memory session store is suitable for local/demo deployment, not multi-process production hosting. Input data, investigation notes, and activity remain only in process memory for the lifetime of the API session. Before a production rollout, use authenticated persistent storage, explicit retention controls, durable audit logging, access control, and environment-specific CORS settings. Direct ERP database connections, Tally `.001` backup restoration, and separate GST reconciliation feeds require an approved integration environment and source-system access; they are deliberately not simulated.

# Teammate 1 — Vardh (Lead Developer / Core Architect)

### Module Contribution (Primary Core Engine — ~75% of Project):
- **Data Ingestion & Canonicalization:** Multi-format file loaders (CSV, XLSX, XLS, Tally XML), canonical field mapping, date & amount standardization, account normalizers, schema validation, ingestion reporting, and missing value imputation.
- **Feature Engineering & Baselines:** Historical vendor baselines, account-pair transition matrices, and statistical anomaly features.
- **Machine Learning & Explainability:** Unsupervised Isolation Forest model training, continuous anomaly scoring, and local SHAP explanation generation.
- **API & Storage Architecture:** FastAPI application, session store, user authentication, REST endpoints, and end-to-end integration test harness.

### How to Push:
1. Open PowerShell or Command Prompt in this folder.
2. Run:
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git branch -M main
   git push -u origin main
   ```
   *Or simply run `.\push_to_github.ps1` (or double-click `push_to_github.bat`).*

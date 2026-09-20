# AI-Powered Financial Audit Anomaly Detection Platform

A complete, enterprise-grade audit-planning and review platform for Chartered Accountants and financial auditors. It ingests complex general ledgers, standardizes accounts and transactions, runs multi-modal statistical and unsupervised machine learning detectors, explains flagged anomalies using SHAP, and aggregates findings into a prioritized audit worklist.

---

## 👥 Engineering Team & Contributions

| Contributor | Role | Domain Modules | Contribution |
| :--- | :--- | :--- | :--- |
| **Vardh** (Lead) | Lead Developer & Architect | Data Ingestion, Cleaning Pipeline, Isolation Forest ML, SHAP Engine, FastAPI Server, Session Storage, E2E Test Suite | **~75% (Primary Core Engine)** |
| **Jheel** | Anomaly Detection Specialist | Benford's Law Chi-Square Engine, Duplicate Transaction Detection, Pattern Filter Rules | **~8%** |
| **Rikhav** | Risk Scoring Engineer | Composite Risk Scoring Engine, Weighted Signal Aggregation, Risk Tiering (High/Med/Low) | **~8%** |
| **Diya** | Frontend & UI Engineer | Next.js 16 Review Platform, Interactive Streamlit Dashboard, Anomaly Charts, Worklist UI | **~9%** |

---

## 🚀 Quick Start

### 1. Backend Service (FastAPI)
```bash
# Navigate to backend and install requirements
cd backend
pip install -r ../requirements.txt

# Start backend server
uvicorn backend.app.main:app --reload --port 8000
```
*API documentation will be available at: http://127.0.0.1:8000/docs*

### 2. Frontend Review Console (Next.js 16)
```bash
# Navigate to frontend and install dependencies
cd frontend
pnpm install

# Start Next.js development server
pnpm dev
```
*Review console will be available at: http://localhost:3000*

### 3. Alternative Demo UI (Streamlit)
```bash
# Start Streamlit application
streamlit run streamlit_app/app.py
```

### 4. Running the Complete Test Suite
```bash
python -m pytest tests/ -v
```

---

## 🛠 Architecture & Capabilities
1. **Multi-Format Ingestion:** Ingests CSV, XLSX, legacy XLS, and Tally ERP XML.
2. **Deterministic Pipelines:** Canonical schemas, standardized dates, validated Dr/Cr postings.
3. **Multi-Detector Suite:**
   - **Isolation Forest ML:** Unsupervised high-dimensional monetary and behavior anomaly scoring.
   - **SHAP Local Explanations:** Explains exact top contributing features in plain English.
   - **Benford's Law:** First-digit distribution deviation analysis.
   - **Duplicate Detection:** Exact and near-duplicate voucher matching.
4. **Audit Evidence:** Detailed drill-down drawers for every transaction with detector signals and review reasons.

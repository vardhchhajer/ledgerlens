# Teammate 3 — Rikhav (Risk Scoring & Aggregation Engine)

### Module Contribution (Risk Engine — ~8% of Project):
- **Composite Risk Aggregation (`backend/app/scoring/risk_engine.py`):** Multi-signal aggregation combining ML Isolation Forest (50%), Duplicate signals (30%), and Benford's Law (20%), with secondary confirmation boosting.
- **Risk Tier Classification:** Assignment of audit risk tiers (HIGH >= 0.70, MEDIUM 0.40–0.69, LOW < 0.40).
- **Top Anomaly Reason Synthesis:** Evidence-based, plain-English explanation formatting for Chartered Accountants.
- **Mathematical Integrity Tests (`tests/test_qa_agent3_math_verify.py`):** Rigorous verification of score distributions and bounded ranges.

### How to Push:
1. Open PowerShell or Command Prompt in this folder.
2. Run:
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push origin main
   ```
   *Or simply run `.\push_to_github.ps1` (or double-click `push_to_github.bat`).*

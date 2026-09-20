# Teammate 2 — Jheel (Anomaly Detectors)

### Module Contribution (Detectors Engine — ~8% of Project):
- **Benford's Law Anomaly Detector (`backend/app/detectors/benford.py`):** First-digit probability analysis, Chi-Square goodness-of-fit calculation, p-value derivation, and statistical deviation scoring.
- **Duplicate Transaction Detector (`backend/app/detectors/duplicates.py`):** Exact duplicate detection, near-duplicate detection with amount and date-window tolerances, and counterparty normalization.
- **Pattern Detectors (`backend/app/detectors/pattern_detectors.py`):** Multi-rule pattern filters and detector contracts.
- **Detector Test Suites (`tests/test_duplicate_cleaner.py`, `tests/test_qa_agent2_norm_val.py`):** Rigorous verification of detector thresholds.

### How to Push:
1. Open PowerShell or Command Prompt in this folder.
2. Run:
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push origin main
   ```
   *Or simply run `.\push_to_github.ps1` (or double-click `push_to_github.bat`).*

# Bumblebeat — Heart‑Sound Journal (Wellness)

Bumblebeat helps you **make consistent heart‑sound recordings** and shows how similar a new recording is to **your own** past recordings.  
It is a **general‑wellness** journaling tool. **It does not detect, diagnose, treat, or monitor any disease.**

> If you think you may be experiencing a medical emergency, call emergency services.

---

## Quick start (local)

1. Add your existing Streamlit app file (e.g., `bumblebeat_streamlit_app_v2_3_3.py`) to this repo.
2. Install deps and run:
   ```bash
   pip install -r requirements.txt
   streamlit run bumblebeat_streamlit_app_v2_3_3.py
   ```
3. (Optional) Enable the **History & Drift** view by following `docs/DRIFT_HISTORY.md`.

## Deploy to Streamlit Cloud

- See **`DEPLOYING_TO_STREAMLIT_CLOUD.md`** for step‑by‑step instructions.
- Ensure the App file points at your Streamlit script (e.g., `bumblebeat_streamlit_app_v2_3_3.py`).

## What this repository contains

- Wellness‑lane documentation and copy:
  - `docs/ABOUT.md`, `docs/ONBOARDING.md`, `docs/RESULTS.md`
  - `docs/REGULATORY_SAFETY.md`, `docs/PRIVACY.md`
  - `docs/EVIDENCE_PLAN.md` (repeatability mini‑study)
  - `docs/CHANGES_SUMMARY.md` (what’s different in this build)
- UI text bundle: `i18n/UI_STRINGS.json`
- Streamlit theme config: `.streamlit/config.toml`
- Community docs: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`
- License: `LICENSE` (MIT by default — replace if you prefer)
- Reports scaffold: `reports/non_clinical_consistency/` with CSV template

## Intended use (wellness lane)

- **We do say:** “Shows how similar a recording is to your own past recordings,” “Helps you make consistent recordings,” “Personal audio journal.”
- **We do not say:** “Detects abnormalities,” “Monitors your condition,” “Alerts,” “Worsening,” or any disease‑specific claims.

## Disclaimer

Bumblebeat is **not** a medical device. It provides **signal‑similarity feedback** only and is **not** a substitute for professional diagnosis or treatment.

**Docs refreshed:** 2025-08-09 23:17 CDT

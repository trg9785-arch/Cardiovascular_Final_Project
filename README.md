---
title: Cardiovascular Assessment Support Prototype
emoji: 🫀
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
---

# QM 389 Final Submission Deployment Bundle

Lean, self-contained deployment package for **Cardiovascular Disease Classification & Assessment Support** (`app.py`).

## Hosting Routes

1. **Preferred — Streamlit Community Cloud:** Push the contents of `submission/` (or the full repository root) to GitHub, connect via [share.streamlit.io](https://share.streamlit.io), select Python `3.13` in Advanced Settings, point to `app.py`, and deploy.
2. **Alternative — Hugging Face Spaces (Docker SDK):** Create a new Space selecting **Docker** as the SDK and upload the contents of `submission/`. `Dockerfile` and the YAML frontmatter above expose Streamlit on port `7860`.

## Raw vs. Analytical Dataset Versions

- **Raw Source (`data/raw/cardio_train.csv`):** Unmodified Kaggle `sulianova/cardiovascular-disease-dataset` file (`70,000` rows × `13` semicolon-delimited columns, `0` missing entries, `70,000` unique IDs; SHA-256 `21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c`).
- **Analytical Cohort (Derived via `src/prepare_data.py`):** Excludes `1,522` records (`2.17%`) failing validity or plausibility bounds (`ap_hi` outside `[70, 240]`, `ap_lo` outside `[40, 140]`, `ap_lo >= ap_hi`, `pulse_pressure < 15`, `height` outside `[125, 220] cm`, `weight` outside `[35, 200] kg`, `BMI` outside `[12, 65] kg/m²`), leaving `68,478` eligible records partitioned with zero profile overlap into `54,783` Development (`80%`) and `13,695` Held-Out Test (`20%`). The live app enforces these exact domain bounds via `data/processed/cleaning_config.json` and runs frozen Set A (`5` features) and Set B (`12` features) `HistGradientBoostingClassifier` pipelines (`models/*.joblib`).

## Local Launch Command

```bash
pip install -r requirements.txt
streamlit run app.py
```

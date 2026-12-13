# Cardiovascular Disease Classification & Assessment Support Prototype

**[Open the Live Dashboard](https://cardiovascularfinalproject-8w5w3tehkwcvpfpfp3racn.streamlit.app/)**

This project applies the **Problem → Data → Insights → Deployment (PDID)** analytics framework to evaluate how accurately routine health measurements and self-reported lifestyle indicators classify recorded cardiovascular disease (CVD) presence at examination. By comparing a demographic-and-lifestyle baseline feature set against an expanded set that adds physical examination and laboratory measurements, the analysis quantifies the classification value of clinical vitals and deploys the frozen model pipeline in an interactive Streamlit application.

---

## Business Problem and Intended User

- **Assumed Organizational Scenario:** A healthcare organization operates with limited clinician capacity for comprehensive cardiovascular assessments and needs a consistent, auditable way to prioritize patient records for review.
- **Intended Decision Maker:** An analytics manager responsible for cardiovascular assessment support services.
- **Decision Relevance of Feature-Set Comparison:** Comparing models trained solely on demographic and self-reported lifestyle inputs against models that add blood pressure, anthropometrics, cholesterol, and glucose tiers shows whether collecting routine examination measurements provides meaningful classification lift.
- **Scope of Prioritization:** Ranking records by predicted score is presented as an **illustrative supporting use case** for capacity-constrained triage, not a demonstrated clinical workflow.

---

## Primary Research Question

> **“How accurately can health measurements and lifestyle indicators classify recorded cardiovascular disease, and does adding examination measurements improve performance beyond demographic and lifestyle information?”**

---

## Dataset and Preparation

- **Source and Provenance:** *Cardiovascular Disease dataset* (`cardio_train.csv`), publicly hosted on Kaggle by **Svetlana Ulianova** (`sulianova/cardiovascular-disease-dataset`). Per local documentation ([`Dataset_Description.md`](data/documentation/Dataset_Description.md)), all values were recorded at the moment of medical examination across objective, examination, and subjective fields.
- **What Is Unknown:** The Kaggle publisher is distinct from the original data collector. Collection dates, originating country or healthcare institution(s), sampling design (the cohort has a ~50% disease share rather than general population prevalence), exact diagnostic criteria used to assign `cardio = 1`, and the demographic mapping for `gender` codes (`1` vs. `2`) are undocumented. Accordingly, `gender` is kept strictly unmapped (`Gender 1` and `Gender 2`).
- **Cohort and Variables:**
  - **Raw dataset:** `70,000` semicolon-delimited records × `13` columns (`0` missing entries, `70,000` unique `id` values).
  - **Target (`cardio`):** Binary indicator of recorded CVD presence at examination (`49.97%` positive in raw data; `49.49%` in retained cohort).
  - **Predictors (`11` raw fields):** `age` (days), `gender` (`{1, 2}`), `height` (cm), `weight` (kg), `ap_hi` (systolic BP, mmHg), `ap_lo` (diastolic BP, mmHg), `cholesterol` (`1–3` tier), `gluc` (`1–3` tier), `smoke` (`0/1`), `alco` (`0/1`), and `active` (`0/1`).
- **Preparation Rules and Analytical Assumptions:**
  - Retained **`68,478` records (`97.83%`)** after excluding `1,522` records (`2.17%`) across eight sequential rules: `1,412` net exclusions from blood-pressure checks (`ap_hi <= 0` or `ap_lo <= 0`, `ap_lo >= ap_hi`, `ap_hi` outside `[70, 240]` mmHg, `ap_lo` outside `[40, 140]` mmHg, and pulse pressure `< 15` mmHg) and `110` additional net exclusions from anthropometric bounds (`height` outside `[125, 220]` cm, `weight` outside `[35, 200]` kg, and derived BMI outside `[12, 65]` kg/m²).
  - Beyond physical impossibilities (`ap_hi <= 0`, `ap_lo <= 0`, `ap_lo >= ap_hi`), these numeric limits are **documented analytical plausibility assumptions** rather than universal clinical thresholds. Suspicious or extreme values (such as `953` excluded rows with `ap_lo >= 500`) were excluded transparently rather than silently altered, because the source data lacks audit logs to verify whether any specific reading reflects a recording anomaly or an unusual clinical observation.
  - **Derived Features:** Converted `age` to `age_years` (`age / 365.25`) and derived `bmi` (`weight / (height / 100)²`). Derived `pulse_pressure` (`ap_hi - ap_lo`) and mean arterial pressure (`map`) were used in exploratory analysis and quality checks only and excluded from predictive modeling because they are exact linear combinations of `ap_hi` and `ap_lo`.
  - **Matching Predictor Profiles:** `82` rows (`41` pairs, including `17` pairs with differing `cardio` values) shared identical 11-predictor profiles. All `82` rows were retained as plausible distinct encounters and kept together during partitioning and cross-validation via `profile_id` grouping.
  - **Selection Effects and Development-Only Sensitivity:** Excluded records (`N = 1,522`) carried a much higher recorded CVD share (`71.68%`) than retained records (`49.49%`), largely driven by excluded records with `ap_lo >= 500` (`84.37%` CVD). A development-only sensitivity check (assigning partition membership to newly admitted records deterministically before inspecting outcomes) confirmed stability across Permissive (`N = 54,900`, `49.47%` CVD, CV ROC-AUC `0.8006`), Primary (`N = 54,783`, `49.49%` CVD, CV ROC-AUC `0.8012`), and Strict (`N = 54,499`, `49.41%` CVD, CV ROC-AUC `0.8005`) policies—while noting that stable aggregate metrics do not eliminate underrepresentation of excluded subgroups.

---

## Analytical Approach

- **Predefined Predictor Sets:**
  - **Set A (Demographic + Lifestyle, `5` raw inputs):** `age_years`, `gender` (one-hot encoded `{1, 2}`), `smoke`, `alco`, and `active`.
  - **Set B (Set A + Examination and Body Measurements, `12` raw inputs):** Set A plus `height`, `weight`, `bmi`, `ap_hi`, `ap_lo`, and one-hot encoded `cholesterol` (`{1, 2, 3}`) and `gluc` (`{1, 2, 3}`).
- **Models and Validation Safeguards:**
  - Benchmarked a no-feature `DummyClassifier(strategy="most_frequent")`, L2-regularized `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`.
  - Preserved the midterm `80/20` profile-grouped split: **Development (`N = 54,783`)** and **Held-Out Test (`N = 13,695`)** with zero profile overlap. Earlier midterm verification scripts checked the aggregate test outcome balance (`49.49%`), so the test partition is described as held out from all model training, hyperparameter tuning, calibration, and threshold selection rather than never inspected in aggregate.
  - Evaluated all candidates on Development using **5-fold `StratifiedGroupKFold`** grouped by `profile_id`, with `StandardScaler` and `OneHotEncoder` fitted strictly inside each training fold via `ColumnTransformer` + `Pipeline`.
  - **Selected Model (`models/model_metadata.json`):** `HistGradientBoostingClassifier` (`learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=50`) on Set B, frozen with native uncalibrated probabilities (development OOF Brier `0.1805`, ECE `0.0040`, where sigmoid and isotonic CV calibration yielded `< 0.0005` Brier change) and a pre-specified **`0.50`** decision threshold before single held-out test evaluation.

---

## Key Results

### Held-Out Test Performance (`N = 13,695`; Frozen Pipeline Evaluation)

| Predictor Set & Model | ROC-AUC (95% Cluster-Boot CI) | Average Precision (AP) (95% CI) | Brier Score | Accuracy | Recall | Specificity | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline (`most_frequent`) | `0.5000` | `0.4949` | `0.4949` | `50.51%` | `0.00%` | `100.00%` | `0.00%` | `0.000` |
| Set A: `HistGradientBoosting` | `0.6425` (`0.6338–0.6518`) | `0.6212` (`0.6089–0.6339`) | `0.2341` | `60.12%` | `58.17%` | `62.04%` | `60.02%` | `0.591` |
| **Set B: `HistGradientBoosting`** | **`0.8038`** (`0.7964–0.8112`) | **`0.7890`** (`0.7788–0.7988`) | **`0.1797`** | **`73.53%`** | **`68.95%`** | **`78.01%`** | **`75.44%`** | **`0.721`** |

*Note: Development 5-fold CV ROC-AUC was `0.6412 (±0.0017)` for Set A `HistGradientBoosting` and `0.8012 (±0.0010)` for Set B `HistGradientBoosting` (vs. Set B Logistic Regression `0.7914` and Random Forest `0.8000`). Average Precision (`average_precision_score`) summarizes precision across score thresholds as a weighted mean step metric rather than a trapezoidal precision-recall area.*

- **Plain-Language Metric Guide:**
  - **ROC-AUC (`0.8038`):** In ~80.4% of randomly paired cases (one with recorded CVD and one without), the model assigns a higher score to the positive record.
  - **Recall (`68.95%`):** Of the `6,777` held-out records with recorded CVD, the model flags `4,673` at threshold `0.50` (`2,104` false negatives).
  - **Precision (`75.44%`):** Of the `6,194` records flagged at threshold `0.50`, `4,673` have recorded CVD (`1,521` false positives).

![Model comparison across development cross-validation and held-out Set A vs Set B test performance](outputs/figures/fig04_model_comparison_and_incremental_value.png)

### Decision-Relevant Takeaways
- **Direct Answer to the Research Question:** Demographics and lifestyle alone classify recorded CVD modestly (`0.6425` held-out ROC-AUC). Adding physical examination and laboratory measures produces a **`+0.1613` ROC-AUC lift** (95% CI: `0.1515–0.1699`) and **`+0.1678` Average Precision lift** (`0.1552–0.1792`), driven primarily by systolic blood pressure (`ap_hi`), age, and cholesterol tier.
- **Retrospective Prioritization Estimates (`N = 13,695`, `49.49%` base rate):** Under assumed review-capacity limits, ranking records by Set B score captures `1,208` positive records in the top `10%` (`1,370` reviews; `88.18%` precision, `1.78x` lift over random selection), `2,341` in the top `20%` (`2,739` reviews; `85.47%` precision, `1.73x` lift), and `3,431` in the top `30%` (`4,108` reviews; `83.52%` precision, `50.63%` of all positive records, `1.69x` lift). These are retrospective enrichment estimates within this dataset, not demonstrated cost savings or clinical outcomes.

![Held-out prioritization efficiency across 10, 20, and 30 percent capacity scenarios and subgroup error trade-offs](outputs/figures/fig07_prioritization_and_subgroups.png)

---

## Dashboard Features ([`app.py`](app.py))

The Streamlit application runs entirely from frozen serialized pipelines and precomputed evaluation tables—**no model training occurs at startup**.

1. **Overview:** Presents the primary research question, cohort scope (`68,478` retained records), Set A vs. Set B held-out headline metrics (`0.6425` vs. `0.8038` ROC-AUC), organizational scenario, and responsible-interpretation guardrails.
2. **Explore Data & Preparation:** Displays development-only (`N = 54,783`) EDA figures and tables covering cohort reconciliation, exclusion rules, selection comparisons, numeric distributions, coded gender, lifestyle indicators, continuous vs. categorical predictor associations, and preparation sensitivity.
3. **Estimate & Validate:** Interactive estimator accepting age (years), unmapped gender (`Gender 1` / `Gender 2`), height (cm), weight (kg), blood pressure (mmHg), cholesterol tier, glucose tier, and lifestyle flags. Validates all inputs strictly against [`data/processed/cleaning_config.json`](data/processed/cleaning_config.json) (blocking out-of-range or inverted BP without silent clipping), displays Set B and Set A estimates side by side, includes one-click example profiles (`Example A: Lower`, `Example B: Higher`, `Example C: Invalid BP`, `Reset to Default`), and separates an **exploratory** display cutoff slider from the frozen `0.50` evaluation threshold.
4. **Model Evidence & Limits:** Surfaces development CV benchmarks, held-out test metrics with cluster-bootstrap CIs, ROC/PR/confusion-matrix evidence, calibration reliability, permutation importance, and age/gender subgroup error breakdowns.
5. **Prioritization Example:** Displays full held-out (`N = 13,695`) capacity tables alongside an interactive **500-record deterministic held-out sample** ([`models/app_demo_cohort_500.csv`](models/app_demo_cohort_500.csv)) clearly distinguished from full-test metrics. Ground-truth `cardio` labels remain hidden in the triage queue and are revealed only in aggregate inside a separate retrospective evaluation expander.

---

## Repository Structure

The deployed application relies on the lean runtime structure below:

```text
├── app.py                              # Main Streamlit application entry point
├── requirements.txt                    # Runtime dependencies pinned for model compatibility
├── .streamlit/
│   └── config.toml                     # Colorway theme and headless telemetry setting
├── data/
│   ├── documentation/
│   │   └── Dataset_Description.md      # Original feature descriptions
│   ├── processed/
│   │   └── cleaning_config.json        # Documented domain rules enforced by app.py
│   └── raw/
│       └── cardio_train.csv            # Unmodified source dataset (70,000 rows)
├── models/
│   ├── app_demo_cohort_500.csv         # 500-row deterministic held-out sample for UI demo
│   ├── final_model_pipeline.joblib     # Frozen Set B HistGradientBoosting pipeline
│   ├── model_metadata.json             # Frozen feature lists, hyperparameters, and test metrics
│   └── set_a_pipeline.joblib           # Frozen Set A HistGradientBoosting pipeline
└── outputs/
    ├── figures/                        # Saved PNG charts rendered in the app and README
    └── tables/                         # Precomputed audit, EDA, CV, test, and prioritization CSVs
```

- **Runtime Asset Roles:** `app.py` loads frozen `.joblib` pipelines once via `@st.cache_resource`, validates user inputs against `data/processed/cleaning_config.json`, and reads static evidence tables and figures from `outputs/`. It does **not** retrain models on launch and does **not** require `deployment_url.txt`.
- **Materials in the Larger Local Project Folder:** Beyond the lean GitHub deployment bundle above, the full local project folder also houses reproduction scripts (`src/`), the executed notebook (`notebooks/final_cardiovascular_analysis.ipynb`), written reports (`outputs/reports/`), vector SVG figures (`outputs/figures/*.svg`), full processed/partition CSVs (`data/processed/cardio_cleaned.csv`, `partition_assignments.csv`, `quality_flags.csv`, `sensitivity_partition_map.csv`), `models/test_predictions_reference.csv`, presentation materials (`presentation/`), prompts (`prompts/`), `archive/midterm/`, `context/`, and `submission/`.

---

## Run Locally

Tested on **Python 3.13** with `scikit-learn==1.9.1` (pinned to match the serialized `.joblib` pipelines). No API keys or external secrets are required.

1. **Clone the repository** *(replace `<YOUR_GITHUB_REPO_URL>` and `<YOUR_REPO_FOLDER>` with your actual GitHub repository URL and folder name)*:
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   cd <YOUR_REPO_FOLDER>
   ```
2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     py -3.13 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3.13 -m venv .venv
     source .venv/bin/activate
     ```
3. **Install dependencies and launch the dashboard:**
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

---

## Deployment

- **Live Application:** [https://cardiovascularfinalproject-8w5w3tehkwcvpfpfp3racn.streamlit.app/](https://cardiovascularfinalproject-8w5w3tehkwcvpfpfp3racn.streamlit.app/)
- **Hosting Setup:** Deployed from GitHub to **Streamlit Community Cloud** with [`app.py`](app.py) as the application entry point, [`requirements.txt`](requirements.txt) for environment setup, and [`.streamlit/config.toml`](.streamlit/config.toml) for theme configuration. *(Note: The live application URL was supplied after deployment and could not be directly accessed from this offline environment.)*

---

## Limitations and Responsible Interpretation

- **Retrospective Classification Only:** Estimates recorded CVD presence at a single examination encounter within this dataset; it **does not** predict future cardiovascular events or disease onset.
- **Not Clinically Validated:** This prototype is an educational analytics solution, not a cleared or validated diagnostic, screening, or clinical decision tool.
- **Non-Causal Associations:** Feature importance (`ap_hi`, `age_years`, `cholesterol`) and bivariate patterns reflect observational dataset structure rather than causal effects. Crude negative associations for smoking and alcohol in EDA reflect age and gender confounding rather than protective effects.
- **Generalizability and Subgroup Error Trade-Offs:** Unknown clinical setting, unknown diagnostic criteria (including potential diagnostic overlap with blood pressure and cholesterol), exclusion of `1,522` records with higher recorded CVD share (`71.68%`), and a ~50% cohort base rate require external validation and recalibration before use elsewhere. Subgroup checks also show age-dependent error shifts at threshold `0.50` (`60–64`: `87.4%` recall, `34.8%` specificity vs. `35–44`: `62.7%` recall, `95.3%` specificity), showing that headline ROC-AUC alone does not guarantee uniform performance across subgroups.

---

## Author and Acknowledgments

- **Author:** Riley Gross — QM 389 Individual Analytics Project
- **Acknowledgments:** Dataset compiled and published on Kaggle by **Svetlana Ulianova** (`sulianova/cardiovascular-disease-dataset`). Built with Python, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`, and `Streamlit`.

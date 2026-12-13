"""
app.py
------
Executive decision-support prototype for QM 389 Final Project:
"How accurately can health measurements and lifestyle indicators classify
recorded cardiovascular disease, and does adding examination measurements
improve performance beyond demographic and lifestyle information?"

Loads frozen scikit-learn pipelines (no model training at startup), validates
inputs strictly against the documented preparation domain, and communicates
retrospective dataset estimates responsibly.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
CONFIG_PATH = BASE_DIR / "data" / "processed" / "cleaning_config.json"

st.set_page_config(
    page_title="CVD Assessment Support Prototype | QM 389",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle colorway-aligned CSS
st.markdown(
    """
    <style>
    .stApp { background-color: #F9F6F0; color: #111111; }
    .metric-card {
        background-color: #E2D8C5;
        border: 1px solid #7F6F55;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .metric-title { font-size: 0.85rem; color: #333333; font-weight: 600; margin-bottom: 4px; }
    .metric-val { font-size: 1.55rem; color: #111111; font-weight: 700; }
    .metric-sub { font-size: 0.80rem; color: #3F3F46; margin-top: 2px; }
    .guardrail-box {
        background-color: #EFE8DA;
        border-left: 4px solid #7F6F55;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.90rem;
        color: #111111;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    """Load frozen pipelines, metadata, domain config, and saved evaluation tables."""
    pipe_b = joblib.load(MODELS_DIR / "final_model_pipeline.joblib")
    pipe_a = joblib.load(MODELS_DIR / "set_a_pipeline.joblib")
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cleaning_cfg = json.load(f)
    return pipe_b, pipe_a, metadata, cleaning_cfg


@st.cache_data
def load_table(filename: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / filename)


@st.cache_data
def load_demo_cohort() -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / "app_demo_cohort_500.csv")


def validate_inputs(
    age_years: float,
    gender: int,
    height_cm: float,
    weight_kg: float,
    ap_hi: int,
    ap_lo: int,
    cholesterol: int,
    gluc: int,
    smoke: int,
    alco: int,
    active: int,
    domain: dict,
) -> tuple[list[str], float]:
    """Validate user inputs against documented modeling domain without clipping."""
    errors = []
    if not (domain["age_years_min"] <= age_years <= domain["age_years_max"]):
        errors.append(
            f"Age ({age_years:.1f} yrs) is outside the modeled cohort domain "
            f"[{domain['age_years_min']:.0f}, {domain['age_years_max']:.0f}] years."
        )
    if gender not in (1, 2):
        errors.append("Gender must be coded 1 or 2.")
    if not (domain["height_min_cm"] <= height_cm <= domain["height_max_cm"]):
        errors.append(
            f"Height ({height_cm:.0f} cm) is outside the documented domain "
            f"[{domain['height_min_cm']}, {domain['height_max_cm']}] cm."
        )
    if not (domain["weight_min_kg"] <= weight_kg <= domain["weight_max_kg"]):
        errors.append(
            f"Weight ({weight_kg:.1f} kg) is outside the documented domain "
            f"[{domain['weight_min_kg']:.0f}, {domain['weight_max_kg']:.0f}] kg."
        )
    if not (domain["ap_hi_min"] <= ap_hi <= domain["ap_hi_max"]):
        errors.append(
            f"Systolic BP ({ap_hi} mmHg) is outside the documented domain "
            f"[{domain['ap_hi_min']}, {domain['ap_hi_max']}] mmHg."
        )
    if not (domain["ap_lo_min"] <= ap_lo <= domain["ap_lo_max"]):
        errors.append(
            f"Diastolic BP ({ap_lo} mmHg) is outside the documented domain "
            f"[{domain['ap_lo_min']}, {domain['ap_lo_max']}] mmHg."
        )
    if ap_lo >= ap_hi:
        errors.append(
            f"Invalid blood pressure pairing: Diastolic BP ({ap_lo} mmHg) must be strictly "
            f"lower than Systolic BP ({ap_hi} mmHg)."
        )
    elif (ap_hi - ap_lo) < domain["pulse_pressure_min"]:
        errors.append(
            f"Pulse pressure ({ap_hi - ap_lo} mmHg) is below the documented minimum "
            f"of {domain['pulse_pressure_min']} mmHg."
        )

    bmi = weight_kg / ((height_cm / 100.0) ** 2) if height_cm > 0 else 0.0
    if height_cm > 0 and not (domain["bmi_min"] <= bmi <= domain["bmi_max"]):
        errors.append(
            f"Derived BMI ({bmi:.1f} kg/m²) falls outside the documented domain "
            f"[{domain['bmi_min']:.0f}, {domain['bmi_max']:.0f}] kg/m²."
        )
    if cholesterol not in (1, 2, 3) or gluc not in (1, 2, 3):
        errors.append("Cholesterol and Glucose tiers must be 1, 2, or 3.")
    if any(v not in (0, 1) for v in (smoke, alco, active)):
        errors.append("Lifestyle indicators must be binary (0 or 1).")
    return errors, bmi


def build_feature_frame(
    age_years: float,
    gender: int,
    height_cm: float,
    weight_kg: float,
    bmi: float,
    ap_hi: int,
    ap_lo: int,
    cholesterol: int,
    gluc: int,
    smoke: int,
    alco: int,
    active: int,
) -> pd.DataFrame:
    """Construct exact feature DataFrame matching training schema."""
    return pd.DataFrame(
        [
            {
                "age_years": float(age_years),
                "gender": int(gender),
                "smoke": int(smoke),
                "alco": int(alco),
                "active": int(active),
                "height": float(height_cm),
                "weight": float(weight_kg),
                "bmi": float(bmi),
                "ap_hi": int(ap_hi),
                "ap_lo": int(ap_lo),
                "cholesterol": int(cholesterol),
                "gluc": int(gluc),
            }
        ]
    )


def show_figure(stem: str, caption: str):
    png_path = FIGURES_DIR / f"{stem}.png"
    if png_path.exists():
        st.image(str(png_path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: {png_path.name}")


# Load assets once
pipe_b, pipe_a, metadata, cleaning_cfg = load_assets()
domain = cleaning_cfg["app_domain"]

# Sidebar Navigation & Scope Notice
st.sidebar.title("QM 389 Prototype")
st.sidebar.caption("Retrospective Cardiovascular Assessment Support")
page = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview",
        "2. Explore Data & Preparation",
        "3. Estimate & Validate",
        "4. Model Evidence & Limits",
        "5. Prioritization Example",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Primary Research Question:**
    How accurately can health measurements and lifestyle indicators classify recorded CVD,
    and does adding examination measurements improve performance beyond demographics & lifestyle?

    **Interpretation Guardrail:**
    Scores represent retrospective estimates of recorded disease presence within this dataset—not
    future risk, undiagnosed disease detection, or personal medical advice.
    """
)


# ==============================================================================
# PAGE 1: OVERVIEW
# ==============================================================================
if page == "1. Overview":
    st.title("Cardiovascular Assessment Support Prototype")
    st.markdown(
        f"**Primary Research Question:** *{metadata['primary_research_question']}*"
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            '<div class="metric-card"><div class="metric-title">Analytical Cohort</div>'
            '<div class="metric-val">68,478</div>'
            '<div class="metric-sub">Retained from 70,000 raw (97.83%)</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="metric-card"><div class="metric-title">Set A Test ROC-AUC</div>'
            f'<div class="metric-val">{metadata["test_metrics_set_a"]["roc_auc"]:.4f}</div>'
            '<div class="metric-sub">Demographic & Lifestyle only</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="metric-card"><div class="metric-title">Set B Test ROC-AUC</div>'
            f'<div class="metric-val">{metadata["test_metrics_set_b"]["roc_auc"]:.4f}</div>'
            '<div class="metric-sub">Set A + Examination Measures</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            '<div class="metric-card"><div class="metric-title">Incremental Lift</div>'
            f'<div class="metric-val">+{metadata["delta_test_roc_auc_b_minus_a"]:.4f}</div>'
            '<div class="metric-sub">ROC-AUC gain from examination data</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Organizational Scenario & Project Goal")
    st.markdown(
        """
        - **Stakeholder:** Analytics Manager supporting cardiovascular assessment workflows.
        - **Assumed Scenario:** A healthcare organization with limited clinician assessment capacity needs a consistent, transparent way to estimate recorded cardiovascular disease likelihood and prioritize records for clinician review.
        - **Project Goal:** Develop, rigorously evaluate, and deploy a retrospective classification prototype that quantifies the incremental value of physical examination measurements over demographics/lifestyle alone and supports clear interpretation by non-technical stakeholders.
        - **Selected Model:** Frozen `HistGradientBoostingClassifier` (`learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=50`) trained on **Development (`N = 54,783`)** and evaluated once on profile-isolated **Held-Out Test (`N = 13,695`)**.
        """
    )

    st.markdown(
        '<div class="guardrail-box"><strong>Scope & Responsible Interpretation:</strong> '
        "The target variable (<code>cardio</code>) reflects recorded CVD presence at a single examination in a ~50%-prevalence benchmark dataset (Kaggle: <em>sulianova/cardiovascular-disease-dataset</em>). "
        "This tool does <strong>not</strong> predict future cardiovascular events, detect previously undiagnosed illness, or replace clinical evaluation.</div>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# PAGE 2: EXPLORE DATA & PREPARATION
# ==============================================================================
elif page == "2. Explore Data & Preparation":
    st.title("Exploratory Data Analysis & Preparation Evidence")
    st.caption("All exploratory distributions and correlations are computed strictly on the Development partition (N = 54,783).")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Cohort & Selection Audit",
        "Disease Drivers (All Predictors)",
        "Predictor Relationships",
        "Preparation Sensitivity",
    ])

    with tab1:
        show_figure("fig01_cohort_and_quality_summary", "Cohort reconciliation (N=70,000 to N=68,478) and exclusion selection comparison.")
        st.markdown("**8 Preparation Rules (Validity vs. Analytical Plausibility Assumptions)**")
        st.dataframe(load_table("exclusion_rules_detail.csv"), width="stretch", hide_index=True)
        st.markdown("**Retained vs. Excluded Selection Comparison**")
        st.dataframe(load_table("selection_bias_comparison.csv"), width="stretch", hide_index=True)

    with tab2:
        show_figure("fig02_eda_consolidated_drivers", "Development cohort (N=54,783) recorded CVD rates across age, BP stage, lab tiers, gender, and lifestyle.")
        st.markdown("**Complete Categorical & Binned Outcome Summary (Development N = 54,783)**")
        st.dataframe(load_table("eda_categorical_outcome_rates.csv"), width="stretch", hide_index=True)
        st.markdown("**Numeric Feature Distributions Overall and by Recorded CVD Status**")
        st.dataframe(load_table("eda_numeric_distributions.csv"), width="stretch", hide_index=True)

    with tab3:
        show_figure("fig03_eda_predictor_relationships", "Separate correlation/association matrices for continuous vs. categorical predictors.")
        st.info(
            "Derived `pulse_pressure` and `map` correlate strongly with `ap_hi` and `ap_lo` (r = 0.84–0.94) "
            "and are exact linear combinations; therefore they are excluded from predictive modeling inputs."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Continuous Pearson Correlations**")
            st.dataframe(load_table("eda_numeric_pearson_corr.csv"), width="stretch")
        with c2:
            st.markdown("**Categorical Bias-Corrected Cramér's V**")
            st.dataframe(load_table("eda_categorical_cramers_v.csv"), width="stretch")

    with tab4:
        show_figure("fig08_preparation_sensitivity", "Development-only sensitivity across Permissive, Primary, and Strict thresholds.")
        st.markdown("**Development-Only Model CV Sensitivity Across Policies**")
        st.dataframe(load_table("dev_model_sensitivity.csv"), width="stretch", hide_index=True)


# ==============================================================================
# PAGE 3: PREDICT & VALIDATE
# ==============================================================================
elif page == "3. Estimate & Validate":
    st.title("Interactive Record Estimator & Domain Validation")
    st.markdown(
        "Enter synthetic or representative examination measurements below. All inputs are validated against the "
        "documented modeling domain (`cleaning_config.json`) without silent clipping."
    )

    # Preset definitions in session state
    PRESETS = {
        "Default Moderate Profile": dict(
            age=54.0, gender=1, height=165, weight=74.0, ap_hi=130, ap_lo=80,
            chol=1, gluc=1, smoke=0, alco=0, active=1
        ),
        "Example A: Lower Likelihood Profile": dict(
            age=41.0, gender=1, height=166, weight=64.0, ap_hi=115, ap_lo=75,
            chol=1, gluc=1, smoke=0, alco=0, active=1
        ),
        "Example B: Higher Likelihood Profile": dict(
            age=61.0, gender=2, height=170, weight=92.0, ap_hi=160, ap_lo=95,
            chol=3, gluc=2, smoke=1, alco=0, active=0
        ),
        "Example C: Invalid Input Test (Inverted BP)": dict(
            age=52.0, gender=1, height=165, weight=72.0, ap_hi=120, ap_lo=150,
            chol=1, gluc=1, smoke=0, alco=0, active=1
        ),
    }

    if "inp_age" not in st.session_state:
        p = PRESETS["Default Moderate Profile"]
        st.session_state.update({
            "inp_age": p["age"], "inp_gender": p["gender"], "inp_height": p["height"],
            "inp_weight": p["weight"], "inp_ap_hi": p["ap_hi"], "inp_ap_lo": p["ap_lo"],
            "inp_chol": p["chol"], "inp_gluc": p["gluc"], "inp_smoke": p["smoke"],
            "inp_alco": p["alco"], "inp_active": p["active"],
        })

    def apply_preset(preset_name: str):
        p = PRESETS[preset_name]
        st.session_state["inp_age"] = p["age"]
        st.session_state["inp_gender"] = p["gender"]
        st.session_state["inp_height"] = p["height"]
        st.session_state["inp_weight"] = p["weight"]
        st.session_state["inp_ap_hi"] = p["ap_hi"]
        st.session_state["inp_ap_lo"] = p["ap_lo"]
        st.session_state["inp_chol"] = p["chol"]
        st.session_state["inp_gluc"] = p["gluc"]
        st.session_state["inp_smoke"] = p["smoke"]
        st.session_state["inp_alco"] = p["alco"]
        st.session_state["inp_active"] = p["active"]

    st.markdown("**Load Representative Example or Reset:**")
    p_cols = st.columns(4)
    with p_cols[0]:
        st.button("Example A: Lower", on_click=apply_preset, args=("Example A: Lower Likelihood Profile",), width="stretch")
    with p_cols[1]:
        st.button("Example B: Higher", on_click=apply_preset, args=("Example B: Higher Likelihood Profile",), width="stretch")
    with p_cols[2]:
        st.button("Example C: Invalid BP", on_click=apply_preset, args=("Example C: Invalid Input Test (Inverted BP)",), width="stretch")
    with p_cols[3]:
        st.button("Reset to Default", on_click=apply_preset, args=("Default Moderate Profile",), width="stretch")

    st.markdown("---")
    c_left, c_right = st.columns([1.15, 0.85])

    with c_left:
        st.subheader("1. Demographic & Lifestyle Inputs (Set A)")
        a1, a2, a3 = st.columns(3)
        with a1:
            age_years = st.number_input("Age (years)", min_value=18.0, max_value=95.0, step=0.5, key="inp_age", help="Modeled domain: 29–66 years")
            gender = st.selectbox("Coded Gender (Unmapped)", [1, 2], format_func=lambda x: f"Gender {x}", key="inp_gender")
        with a2:
            smoke = st.selectbox("Smoking (Self-Report)", [0, 1], format_func=lambda x: "1: Smoker" if x == 1 else "0: Non-smoker", key="inp_smoke")
            alco = st.selectbox("Alcohol Intake (Self-Report)", [0, 1], format_func=lambda x: "1: Alcohol intake" if x == 1 else "0: Non-drinker", key="inp_alco")
        with a3:
            active = st.selectbox("Physical Activity (Self-Report)", [0, 1], format_func=lambda x: "1: Physically active" if x == 1 else "0: Inactive", key="inp_active")

        st.subheader("2. Physical Examination & Lab Measurements (Added in Set B)")
        b1, b2, b3 = st.columns(3)
        with b1:
            height_cm = st.number_input("Height (cm)", min_value=50, max_value=250, step=1, key="inp_height", help="Modeled domain: 125–220 cm")
            weight_kg = st.number_input("Weight (kg)", min_value=10.0, max_value=250.0, step=0.5, key="inp_weight", help="Modeled domain: 35–200 kg")
        with b2:
            ap_hi = st.number_input("Systolic BP (mmHg)", min_value=-50, max_value=350, step=5, key="inp_ap_hi", help="Modeled domain: 70–240 mmHg")
            ap_lo = st.number_input("Diastolic BP (mmHg)", min_value=-50, max_value=300, step=5, key="inp_ap_lo", help="Modeled domain: 40–140 mmHg, < Systolic")
        with b3:
            chol = st.selectbox("Cholesterol Tier", [1, 2, 3], format_func=lambda x: {1: "1: Normal", 2: "2: Above Normal", 3: "3: Well Above Normal"}[x], key="inp_chol")
            gluc = st.selectbox("Glucose Tier", [1, 2, 3], format_func=lambda x: {1: "1: Normal", 2: "2: Above Normal", 3: "3: Well Above Normal"}[x], key="inp_gluc")

        exp_thresh = st.slider(
            "Exploratory Classification Cutoff (for local display only; does not alter frozen evaluation threshold 0.50)",
            min_value=0.30, max_value=0.70, value=0.50, step=0.05,
        )

    with c_right:
        st.subheader("Model Estimate Output")
        errors, bmi_val = validate_inputs(
            age_years, gender, height_cm, weight_kg, ap_hi, ap_lo,
            chol, gluc, smoke, alco, active, domain
        )

        if errors:
            st.error("**Unsupported Input Values — Prediction Blocked**")
            for err in errors:
                st.markdown(f"- {err}")
            st.info(
                "No silent clipping or column swapping is performed. Adjust inputs back into the "
                "documented modeling domain to generate an estimate."
            )
        else:
            X_in = build_feature_frame(
                age_years, gender, height_cm, weight_kg, bmi_val,
                ap_hi, ap_lo, chol, gluc, smoke, alco, active
            )
            score_b = float(pipe_b.predict_proba(X_in[metadata["set_b_features"]])[:, 1][0])
            score_a = float(pipe_a.predict_proba(X_in[metadata["set_a_features"]])[:, 1][0])

            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Estimated Likelihood of Recorded CVD (Set B Full Model)</div>'
                f'<div class="metric-val">{score_b * 100:.1f}% <span style="font-size:1rem;color:#3F3F46;">(score = {score_b:.4f})</span></div>'
                f'<div class="metric-sub">Derived BMI: {bmi_val:.1f} kg/m² | Pulse Pressure: {ap_hi - ap_lo} mmHg</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Demographic & Lifestyle Only Estimate (Set A Comparison)</div>'
                f'<div class="metric-val">{score_a * 100:.1f}% <span style="font-size:1rem;color:#3F3F46;">(score = {score_a:.4f})</span></div>'
                f'<div class="metric-sub">Difference from adding exam measurements: {(score_b - score_a) * 100:+.1f} percentage points</div></div>',
                unsafe_allow_html=True,
            )

            frozen_flag = "Flagged for Priority Review (>= 0.50)" if score_b >= 0.50 else "Below Frozen 0.50 Cutoff"
            exp_flag = f"Flagged (>= {exp_thresh:.2f})" if score_b >= exp_thresh else f"Below {exp_thresh:.2f}"
            st.markdown(
                f"- **Frozen Evaluation Cutoff (`0.50`):** {frozen_flag}\n"
                f"- **Exploratory Cutoff (`{exp_thresh:.2f}`):** {exp_flag}"
            )
            st.markdown(
                '<div class="guardrail-box"><strong>Plain-Language Interpretation:</strong> '
                f'Within this benchmark cohort, records with these inputs had an estimated <strong>{score_b * 100:.1f}%</strong> '
                "probability of having recorded CVD at examination. This score is a retrospective model estimate for workflow "
                "prioritization support—not a personal medical risk score or clinical diagnosis.</div>",
                unsafe_allow_html=True,
            )


# ==============================================================================
# PAGE 4: MODEL EVIDENCE & LIMITS
# ==============================================================================
elif page == "4. Model Evidence & Limits":
    st.title("Model Evidence, Predictor-Set Comparison & Limitations")

    st.subheader("1. Answer to Primary RQ: Model Comparison & Incremental Value")
    show_figure("fig04_model_comparison_and_incremental_value", "Development CV benchmarks across 4 model families and held-out Set B vs. Set A comparison.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Development 5-Fold CV Comparison (N = 54,783)**")
        st.dataframe(load_table("model_cv_family_comparison.csv"), width="stretch", hide_index=True)
    with c2:
        st.markdown("**Frozen Held-Out Test Summary (N = 13,695)**")
        st.dataframe(load_table("test_evaluation_summary.csv"), width="stretch", hide_index=True)
        st.markdown("**Cluster-Bootstrap 95% CIs (1,000 Resamples)**")
        st.dataframe(load_table("test_bootstrap_cis.csv"), width="stretch", hide_index=True)

    st.subheader("2. Discrimination, Errors, Calibration & Feature Importance")
    show_figure("fig05_selected_model_discrimination_errors", "Held-out ROC curves, Precision-Recall curves, and Confusion Matrix (threshold = 0.50).")
    show_figure("fig06_calibration_and_importance", "Held-out calibration reliability curve and development permutation importance (non-causal).")

    st.subheader("3. Subgroup Error Profiles & Key Limitations")
    st.dataframe(load_table("test_subgroup_metrics.csv"), width="stretch", hide_index=True)
    st.warning(
        "**Key Limitations:** (1) Similar headline AUCs across coded gender do not establish fairness; older bands (`60–64`) "
        "show high recall (`87.4%`) but low specificity (`34.8%`), while younger cases (`35–44`) show lower recall (`58–63%`). "
        "(2) Unknown clinical setting and diagnostic criteria mean diagnostic overlap with BP/cholesterol cannot be ruled out. "
        "(3) Cohort prevalence (`49.5%`) requires recalibration before use in any external clinical population."
    )


# ==============================================================================
# PAGE 5: PRIORITIZATION EXAMPLE
# ==============================================================================
elif page == "5. Prioritization Example":
    st.title("Supporting Use Case: Capacity-Constrained Prioritization")
    st.markdown(
        "Under the assumed organizational scenario (limited clinician review capacity), records are ranked by the frozen "
        "Set B model score. Below are **full held-out test (`N = 13,695`)** capacity scenarios followed by an "
        "**illustrative 500-record held-out sample** for interactive queue inspection."
    )

    show_figure("fig07_prioritization_and_subgroups", "Full held-out test prioritization lift (10%/20%/30% scenarios) and subgroup error trade-offs.")
    st.markdown("**Full Held-Out Test Prioritization Scenarios (N = 13,695; 6,777 CVD Cases; 49.49% Base Rate)**")
    st.dataframe(load_table("test_prioritization_scenarios.csv"), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Interactive Batch Queue Demo (Deterministic 500-Record Sample)")
    st.caption("Clearly labeled 500-row deterministic held-out sample for UI responsiveness—not full-test metrics. Ground-truth outcomes are separated from the operational queue.")

    df_demo = load_demo_cohort().copy()
    # Re-score live with frozen pipeline to prove live scoring rather than static display
    df_demo["model_score"] = pipe_b.predict_proba(df_demo[metadata["set_b_features"]])[:, 1]
    df_ranked = df_demo.sort_values(by=["model_score", "id"], ascending=[False, True]).reset_index(drop=True)
    df_ranked["queue_rank"] = np.arange(1, len(df_ranked) + 1)

    cap_pct = st.select_slider("Assumed Review Capacity Scenario (%)", options=[10, 20, 30], value=20)
    k_rows = int(round(len(df_ranked) * (cap_pct / 100.0)))
    queue_view = df_ranked.iloc[:k_rows][
        ["queue_rank", "id", "age_years", "ap_hi", "ap_lo", "cholesterol", "bmi", "model_score"]
    ].copy()
    queue_view["age_years"] = queue_view["age_years"].round(1)
    queue_view["bmi"] = queue_view["bmi"].round(1)
    queue_view["model_score"] = queue_view["model_score"].round(4)

    st.markdown(f"**Prioritized Clinician Review Queue (Top {cap_pct}% = {k_rows} of 500 sampled records, Ground Truth Hidden)**")
    st.dataframe(queue_view, width="stretch", hide_index=True)

    with st.expander("Evaluation View: Reveal Aggregate Sample Outcomes (Not Visible During Operational Triage)"):
        sample_base = df_ranked["cardio"].mean()
        sample_cases = int(df_ranked.iloc[:k_rows]["cardio"].sum())
        total_sample_cases = int(df_ranked["cardio"].sum())
        sample_prec = sample_cases / k_rows
        sample_recall = sample_cases / total_sample_cases
        st.write(
            f"In this 500-record sample (base rate `{sample_base*100:.1f}%`), the top `{cap_pct}%` (`{k_rows}` records) "
            f"contains **`{sample_cases}`** recorded CVD cases (`{sample_prec*100:.1f}%` precision, "
            f"`{sample_recall*100:.1f}%` of sample cases, `{sample_prec/sample_base:.2f}x` lift over random). "
            "Capacity tiers are scenario assumptions, not proven clinical outcomes or staffing savings."
        )

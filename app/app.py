"""
app.py – Alzheimer's Risk Prediction Streamlit Interface
=========================================================
Run with:  streamlit run app/app.py

Requires all model artefacts to be present in models/:
  scaler.pkl, selected_features.pkl, ann_model.pkl,
  naive_bayes.pkl, fusion_weights.pkl, best_fuzzy_params.pkl
"""

import sys
import os

# Ensure the project root is on the Python path so `src` can be imported.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import streamlit as st

from src.inference import predict, MODELS_DIR


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Alzheimer's Risk Prediction",
    page_icon="🧠",
    layout="centered",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .section-header {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        color: #9ca3af;
        margin-top: 1.8rem;
        margin-bottom: 0.2rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #374151;
    }

    /* ── BMI live panel ── */
    .bmi-panel {
        border-radius: 12px;
        padding: 1rem 1.4rem;
        margin: 0.8rem 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .bmi-panel-under  { background:#0d1f3c; border:1px solid #1e40af; }
    .bmi-panel-normal { background:#052e16; border:1px solid #166534; }
    .bmi-panel-over   { background:#1c1a03; border:1px solid #713f12; }
    .bmi-panel-obese  { background:#2d0a0a; border:1px solid #991b1b; }

    .bmi-number {
        font-size: 2.4rem;
        font-weight: 700;
        line-height: 1;
    }
    .bmi-under-txt  { color: #60a5fa; }
    .bmi-normal-txt { color: #4ade80; }
    .bmi-over-txt   { color: #facc15; }
    .bmi-obese-txt  { color: #f87171; }

    .bmi-label {
        font-size: 0.85rem;
        font-weight: 500;
        opacity: 0.8;
        margin-top: 0.2rem;
    }

    /* ── Result card ── */
    .result-card {
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        margin-top: 1.2rem;
        font-weight: 600;
        font-size: 1.1rem;
    }
    .result-low    { background:#052e16; color:#4ade80; border:1px solid #166534; }
    .result-medium { background:#1c1a03; color:#facc15; border:1px solid #713f12; }
    .result-high   { background:#2d0a0a; color:#f87171; border:1px solid #991b1b; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading models…")
def _load_features() -> list:
    path = os.path.join(MODELS_DIR, "selected_features.pkl")
    with open(path, "rb") as fh:
        return pickle.load(fh)


_GENDER_MAP    = {"Male": 0, "Female": 1}
_ETHNICITY_MAP = {"Caucasian": 0, "African American": 1, "Asian": 2, "Other": 3}
_EDUCATION_MAP = {"None": 0, "High School": 1, "Bachelor's": 2, "Higher": 3}
_YESNO_MAP     = {"No": 0, "Yes": 1}

_RANGES = {
    "Age":                     (18,   120,  "years"),
    "SystolicBP":              (60,   250,  "mmHg"),
    "DiastolicBP":             (40,   160,  "mmHg"),
    "CholesterolTotal":        (100,  400,  "mg/dL"),
    "CholesterolLDL":          (30,   300,  "mg/dL"),
    "CholesterolHDL":          (10,   150,  "mg/dL"),
    "CholesterolTriglycerides":(20,   1000, "mg/dL"),
    "MMSE":                    (0,    30,   "score"),
    "FunctionalAssessment":    (0,    10,   "score"),
    "ADL":                     (0,    10,   "score"),
    "AlcoholConsumption":      (0,    20,   "units/week"),
    "PhysicalActivity":        (0,    10,   "hrs/week"),
    "DietQuality":             (0,    10,   "score"),
    "SleepQuality":            (4,    10,   "score"),
}

_RISK_ICON = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}


def _bmi_info(bmi: float) -> tuple[str, str, str]:
    """Returns (category_label, panel_css, text_css)."""
    if bmi < 18.5:
        return "Underweight", "bmi-panel-under", "bmi-under-txt"
    if bmi < 25.0:
        return "Normal weight", "bmi-panel-normal", "bmi-normal-txt"
    if bmi < 30.0:
        return "Overweight", "bmi-panel-over", "bmi-over-txt"
    return "Obese", "bmi-panel-obese", "bmi-obese-txt"


def _section(label: str) -> None:
    st.markdown(f'<div class="section-header">{label}</div>', unsafe_allow_html=True)


def _compute_bmi() -> float:
    """Read height/weight from session_state and return BMI."""
    h = st.session_state.get("height_cm", 170.0)
    w = st.session_state.get("weight_kg", 75.0)
    if h and h > 0:
        return w / ((h / 100.0) ** 2)
    return 27.0


def _render_bmi_panel(bmi: float) -> None:
    cat, panel_css, txt_css = _bmi_info(bmi)
    # WHO range hint
    range_hint = {
        "Underweight": "< 18.5",
        "Normal weight": "18.5 – 24.9",
        "Overweight": "25.0 – 29.9",
        "Obese": "≥ 30.0",
    }[cat]
    st.markdown(f"""
<div class="bmi-panel {panel_css}">
  <div>
    <div class="bmi-number {txt_css}">{bmi:.1f}</div>
    <div class="bmi-label">kg/m²</div>
  </div>
  <div>
    <div style="font-size:1.05rem;font-weight:700;" class="{txt_css}">{cat}</div>
    <div class="bmi-label">WHO range: {range_hint}</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("🧠 Alzheimer's Risk Assessment")
    st.caption("Neuro-Fuzzy · ANN · Naïve Bayes · GA/PSO Optimization")

    try:
        selected_features = _load_features()
    except FileNotFoundError:
        st.error(
            "⚠️ Model artefacts not found. "
            "Please run all training notebooks (01 → 09) first."
        )
        return

    # ------------------------------------------------------------------
    # ── Body Measurements (OUTSIDE the form for live BMI update) ──────
    # ------------------------------------------------------------------
    _section("Body Measurements")
    st.caption("BMI is calculated automatically — no manual entry needed.")

    col_h, col_w = st.columns(2)
    with col_h:
        st.number_input(
            "Height (cm)",
            min_value=100.0, max_value=250.0,
            value=st.session_state.get("height_cm", 170.0),
            step=0.5, format="%.1f",
            key="height_cm",           # stored in session_state
        )
    with col_w:
        st.number_input(
            "Weight (kg)",
            min_value=20.0, max_value=300.0,
            value=st.session_state.get("weight_kg", 75.0),
            step=0.5, format="%.1f",
            key="weight_kg",           # stored in session_state
        )

    # Live BMI panel — re-renders on every script rerun (every change)
    bmi_val = _compute_bmi()
    _render_bmi_panel(bmi_val)

    # ------------------------------------------------------------------
    # ── Rest of the form (submitted together) ─────────────────────────
    # ------------------------------------------------------------------
    errors: list[str] = []
    raw_input: dict   = {}

    # Carry BMI into raw_input before the form runs
    if "BMI" in selected_features:
        raw_input["BMI"] = round(bmi_val, 2)

    with st.form("prediction_form"):

        # ── Demographics ─────────────────────────────────────────────
        _section("Demographics")

        if "Gender" in selected_features:
            gender_label = st.selectbox("Gender", list(_GENDER_MAP.keys()), index=0, key="sel_Gender")
            raw_input["Gender"] = float(_GENDER_MAP[gender_label])

        if "Age" in selected_features:
            raw_input["Age"] = float(
                st.number_input("Age (years)", min_value=18, max_value=120,
                                value=65, step=1, key="ni_Age")
            )

        if "Ethnicity" in selected_features:
            eth_label = st.selectbox("Ethnicity", list(_ETHNICITY_MAP.keys()), index=0, key="sel_Ethnicity")
            raw_input["Ethnicity"] = float(_ETHNICITY_MAP[eth_label])

        if "EducationLevel" in selected_features:
            edu_label = st.selectbox(
                "Education Level", list(_EDUCATION_MAP.keys()), index=2, key="sel_Education"
            )
            raw_input["EducationLevel"] = float(_EDUCATION_MAP[edu_label])

        # ── Cardiovascular ───────────────────────────────────────────
        _section("Cardiovascular")

        cv_fields = [
            ("SystolicBP",              "Systolic Blood Pressure (mmHg)",  130,   1),
            ("DiastolicBP",             "Diastolic Blood Pressure (mmHg)",  80,   1),
            ("CholesterolTotal",        "Total Cholesterol (mg/dL)",       210.0, None),
            ("CholesterolLDL",          "LDL Cholesterol (mg/dL)",         120.0, None),
            ("CholesterolHDL",          "HDL Cholesterol (mg/dL)",          50.0, None),
            ("CholesterolTriglycerides","Triglycerides (mg/dL)",           150.0, None),
        ]
        for feat, label, default, step in cv_fields:
            if feat in selected_features:
                if step is not None:
                    raw_input[feat] = float(
                        st.number_input(label, value=int(default), step=step, key=f"ni_{feat}")
                    )
                else:
                    raw_input[feat] = st.number_input(
                        label, value=float(default), format="%.1f", key=f"ni_{feat}"
                    )

        # Derived cardiovascular
        sys_bp = raw_input.get("SystolicBP", 130.0)
        dia_bp = raw_input.get("DiastolicBP", 80.0)
        chol_t = raw_input.get("CholesterolTotal", 210.0)
        chol_h = raw_input.get("CholesterolHDL", 50.0)

        if "BP_Ratio" in selected_features:
            raw_input["BP_Ratio"] = round(sys_bp / dia_bp if dia_bp else 1.625, 4)
        if "Cholesterol_Ratio" in selected_features:
            raw_input["Cholesterol_Ratio"] = round(chol_t / chol_h if chol_h else 4.2, 4)

        # ── Cognitive Assessment ─────────────────────────────────────
        _section("Cognitive Assessment")

        for feat, label, default in [
            ("MMSE",                 "MMSE Score (0–30)",                   24.0),
            ("FunctionalAssessment", "Functional Assessment Score (0–10)",   6.0),
            ("ADL",                  "Activities of Daily Living (0–10)",    4.0),
        ]:
            if feat in selected_features:
                raw_input[feat] = st.number_input(
                    label, value=float(default), format="%.1f", key=f"ni_{feat}"
                )

        # ── Lifestyle ────────────────────────────────────────────────
        _section("Lifestyle")

        for feat, label, default in [
            ("AlcoholConsumption", "Alcohol Consumption (units/week)", 5.0),
            ("PhysicalActivity",   "Physical Activity (hrs/week)",     4.0),
            ("DietQuality",        "Diet Quality Score (0–10)",        6.0),
            ("SleepQuality",       "Sleep Quality Score (4–10)",       7.0),
        ]:
            if feat in selected_features:
                raw_input[feat] = st.number_input(
                    label, value=float(default), format="%.1f", key=f"ni_{feat}"
                )

        # Lifestyle composite
        if "Lifestyle_Score" in selected_features:
            pa  = raw_input.get("PhysicalActivity", 4.0)
            dq  = raw_input.get("DietQuality", 6.0)
            sq  = raw_input.get("SleepQuality", 7.0)
            alc = raw_input.get("AlcoholConsumption", 5.0)
            raw_input["Lifestyle_Score"] = round(
                (pa / 10.0 + dq / 10.0 + sq / 10.0 - alc / 20.0) / 3.0, 4
            )

        # ── Medical History ──────────────────────────────────────────
        _section("Medical History")

        for feat, label in [
            ("Smoking",                 "Smoking"),
            ("FamilyHistoryAlzheimers", "Family History of Alzheimer's"),
            ("CardiovascularDisease",   "Cardiovascular Disease"),
            ("Diabetes",                "Diabetes"),
            ("Depression",              "Depression"),
            ("HeadInjury",              "History of Head Injury"),
            ("Hypertension",            "Hypertension"),
        ]:
            if feat in selected_features:
                raw_input[feat] = float(
                    _YESNO_MAP[st.selectbox(label, ["No", "Yes"], index=0, key=f"sel_{feat}")]
                )

        # ── Current Symptoms ─────────────────────────────────────────
        _section("Current Symptoms")

        for feat, label in [
            ("MemoryComplaints",          "Memory Complaints"),
            ("BehavioralProblems",        "Behavioral Problems"),
            ("Confusion",                 "Confusion"),
            ("Disorientation",            "Disorientation"),
            ("PersonalityChanges",        "Personality Changes"),
            ("DifficultyCompletingTasks", "Difficulty Completing Tasks"),
            ("Forgetfulness",             "Forgetfulness"),
        ]:
            if feat in selected_features:
                raw_input[feat] = float(
                    _YESNO_MAP[st.selectbox(label, ["No", "Yes"], index=0, key=f"sel_{feat}")]
                )

        st.write("")
        submitted = st.form_submit_button("🔍 Predict Risk", use_container_width=True)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if submitted:
        h = st.session_state.get("height_cm", 170.0)
        w = st.session_state.get("weight_kg", 75.0)

        if not (100 <= h <= 250):
            errors.append(f"Height must be between 100 and 250 cm. You entered {h:.1f} cm.")
        if not (20 <= w <= 300):
            errors.append(f"Weight must be between 20 and 300 kg. You entered {w:.1f} kg.")

        for feat, range_key in {
            "Age": "Age", "SystolicBP": "SystolicBP", "DiastolicBP": "DiastolicBP",
            "CholesterolTotal": "CholesterolTotal", "CholesterolLDL": "CholesterolLDL",
            "CholesterolHDL": "CholesterolHDL",
            "CholesterolTriglycerides": "CholesterolTriglycerides",
            "MMSE": "MMSE", "FunctionalAssessment": "FunctionalAssessment",
            "ADL": "ADL", "AlcoholConsumption": "AlcoholConsumption",
            "PhysicalActivity": "PhysicalActivity",
            "DietQuality": "DietQuality", "SleepQuality": "SleepQuality",
        }.items():
            if feat in raw_input and range_key in _RANGES:
                lo, hi, unit = _RANGES[range_key]
                val = raw_input[feat]
                if not (lo <= val <= hi):
                    errors.append(
                        f"**{feat}** must be between {lo} and {hi} {unit}. "
                        f"You entered {val}."
                    )

        sys_v = raw_input.get("SystolicBP", 130)
        dia_v = raw_input.get("DiastolicBP", 80)
        if sys_v <= dia_v:
            errors.append(f"Systolic BP ({sys_v}) must be greater than Diastolic BP ({dia_v}).")

        ldl = raw_input.get("CholesterolLDL", 0)
        hdl = raw_input.get("CholesterolHDL", 0)
        tot = raw_input.get("CholesterolTotal", 0)
        if tot > 0 and ldl + hdl > tot:
            errors.append(
                f"LDL + HDL cannot exceed Total Cholesterol. "
                f"({ldl:.0f} + {hdl:.0f} = {ldl+hdl:.0f} > {tot:.0f} mg/dL)"
            )

        if errors:
            st.error("### ⚠️ Please fix the following errors:")
            for e in errors:
                st.markdown(f"- {e}")
            return

        # ------------------------------------------------------------------
        # Prediction
        # ------------------------------------------------------------------
        for feat in selected_features:
            raw_input.setdefault(feat, 0.0)

        result = predict(raw_input)
        label  = result["risk_label"]
        icon   = _RISK_ICON.get(label, "⚪")

        css_class = {
            "Low Risk":    "result-low",
            "Medium Risk": "result-medium",
            "High Risk":   "result-high",
        }.get(label, "result-low")

        st.markdown(
            f'<div class="result-card {css_class}">{icon} Diagnosis: {label}</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fused Score",     f"{result['risk_score']:.3f}")
        c2.metric("ANN Probability", f"{result['ann_prob']:.3f}")
        c3.metric("Naïve Bayes",     f"{result['nb_prob']:.3f}")
        c4.metric("Fuzzy Score",     f"{result['fuzzy_score']:.3f}")

        st.progress(
            result["risk_score"],
            text=f"Overall Risk Level: {result['risk_score'] * 100:.1f}%"
        )

        st.divider()
        with st.expander("Model Breakdown"):
            ann_pred   = "Positive" if result["ann_prob"]    >= 0.5 else "Negative"
            nb_pred    = "Positive" if result["nb_prob"]     >= 0.5 else "Negative"
            fuzz_pred  = "Positive" if result["fuzzy_score"] >= 0.5 else "Negative"
            fused_pred = "Positive" if result["prediction"]  == 1   else "Negative"

            st.markdown(f"""
| Model | Score | Prediction |
|---|---|---|
| ANN | {result['ann_prob']:.4f} | {ann_pred} |
| Naïve Bayes | {result['nb_prob']:.4f} | {nb_pred} |
| Fuzzy System | {result['fuzzy_score']:.4f} | {fuzz_pred} |
| **Fused** | **{result['risk_score']:.4f}** | **{fused_pred}** |
""")

    else:
        st.info("Complete the form above and click **Predict Risk**.")


if __name__ == "__main__":
    main()

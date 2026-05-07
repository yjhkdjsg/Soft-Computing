"""
app.py – Alzheimer's Risk Prediction Streamlit Interface (Desktop Redesign)
"""

import sys
import os
import time
import pickle
import streamlit as st
import plotly.graph_objects as go

# Ensure the project root is on the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import predict, MODELS_DIR

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
  page_title="Alzheimer's Risk Assessment",
  page_icon="",
  layout="wide", # Desktop optimized
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def initialize_session_state():
  if "current_step" not in st.session_state:
    st.session_state.current_step = 1
  
  if "form_data" not in st.session_state:
    st.session_state.form_data = {
      "step1": {"height": 170, "weight": 75},
      "step2": {"gender": "Male", "age": 65, "ethnicity": "Caucasian", "education": "Bachelor's"},
      "step3": {
        "systolic_bp": 120, "diastolic_bp": 80, 
        "total_cholesterol": 190, "ldl": 100, 
        "hdl": 50, "triglycerides": 150
      },
      "step4": {"mmse_score": 24, "functional_score": 6, "adl_score": 4},
      "step5": {
        "alcohol_consumption": 2, "physical_activity": 4,
        "diet_quality": 6, "sleep_quality": 7
      },
      "step6": {
        "smoking": False, "family_history": False, "cardiovascular_disease": False,
        "diabetes": False, "depression": False, "head_injury": False,
        "hypertension": False, "memory_complaints": False,
        "behavioral_problems": False, "confusion": False,
        "disorientation": False, "personality_changes": False,
        "task_difficulty": False, "forgetfulness": False
      }
    }
  
  if "completed_steps" not in st.session_state:
    st.session_state.completed_steps = set()
  
  if "step_errors" not in st.session_state:
    st.session_state.step_errors = {}
  
  if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None
  
  if "show_results" not in st.session_state:
    st.session_state.show_results = False

initialize_session_state()

# ---------------------------------------------------------------------------
# CSS Styling & Animations (Desktop Optimized)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@500;600;700&display=swap');
  
  /* Color Variables */
  :root {
    --primary-color: #4ECDC4;
    --primary-dark: #00A8A8;
    --secondary-color: #9CAF88;
    --accent-color: #5B9BD5;
    --background: #F8F9FA;
    --text-primary: #2C3E50;
    --text-secondary: #7F8C8D;
    --border-color: #E8EAED;
    --success-color: #6DC694;
    --warning-color: #F5A623;
    --error-color: #E74C3C;
  }

  /* Reduce Motion Support */
  @media (prefers-reduced-motion: reduce) {
   * {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
   }
  }

  /* Reduce Streamlit App Padding */
  .block-container {
    padding-top: 3.5rem !important;
    padding-bottom: 1rem !important;
  }

  /* Headings & Body */
  h1 { font-family: 'Poppins', sans-serif; font-size: 32px; color: #2C3E50 !important; margin-bottom: 0.2rem !important; }
  h2 { font-family: 'Poppins', sans-serif; font-size: 24px; color: #2C3E50 !important; margin-top: 0.5rem !important; margin-bottom: 0.2rem !important; }
  h3 { font-family: 'Poppins', sans-serif; font-size: 18px; color: #2C3E50 !important; margin-bottom: 0.2rem !important; }
  body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 16px; line-height: 1.6; color: #2C3E50; }
  label { font-size: 14px; color: #7F8C8D !important; font-weight: 500 !important; }

  /* Animations */
  @keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .step-card { animation: fadeInUp 300ms ease-out; }

  @keyframes fillProgress {
    from { width: 0%; }
    to { width: var(--progress-width); }
  }

  @keyframes spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
  }

  .model-card:nth-child(1) { animation: fadeInUp 300ms ease-out 0ms; }
  .model-card:nth-child(2) { animation: fadeInUp 300ms ease-out 100ms; }
  .model-card:nth-child(3) { animation: fadeInUp 300ms ease-out 200ms; }
  .model-card:nth-child(4) { animation: fadeInUp 300ms ease-out 300ms; }

  /* Focus & Hover */
  input:focus, select:focus {
    border-color: #4ECDC4 !important;
    box-shadow: 0 0 0 3px rgba(78, 205, 196, 0.2) !important;
    transition: border-color 200ms, box-shadow 200ms;
  }
  
  button[data-testid="baseButton-secondary"] {
    transition: all 150ms ease-in-out;
    border: 1px solid #4ECDC4 !important;
    color: #4ECDC4 !important;
  }
  button[data-testid="baseButton-secondary"]:hover {
    background-color: #00A8A8 !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(78, 205, 196, 0.2);
  }
  button[data-testid="baseButton-primary"] {
    transition: all 150ms ease-in-out;
    background-color: #4ECDC4 !important;
    color: white !important;
  }
  button[data-testid="baseButton-primary"]:hover {
    background-color: #00A8A8 !important;
    box-shadow: 0 4px 12px rgba(78, 205, 196, 0.2);
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _map_prediction(raw_data):
  """Maps structured form_data to the flat dict expected by src.inference.predict"""
  
  _GENDER_MAP = {"Male": 0, "Female": 1, "Other": 1}
  _ETHNICITY_MAP = {"Caucasian": 0, "African": 1, "Asian": 2, "Hispanic": 3, "Other": 3}
  _EDUCATION_MAP = {"<High School": 0, "High School": 1, "Bachelor's": 2, "Master's": 3, "Doctorate": 3}
  
  s1, s2, s3, s4, s5, s6 = [raw_data[f"step{i}"] for i in range(1,7)]
  
  bmi = s1["weight"] / ((s1["height"] / 100.0) ** 2)
  sys_bp = s3["systolic_bp"]
  dia_bp = s3["diastolic_bp"]
  bp_ratio = round(sys_bp / dia_bp if dia_bp else 1.625, 4)
  chol_t = s3["total_cholesterol"]
  chol_h = s3["hdl"]
  chol_ratio = round(chol_t / chol_h if chol_h else 4.2, 4)
  
  pa = s5["physical_activity"]
  dq = s5["diet_quality"]
  sq = s5["sleep_quality"]
  alc = s5["alcohol_consumption"]
  lifestyle_score = round((pa / 10.0 + dq / 10.0 + sq / 10.0 - alc / 20.0) / 3.0, 4)

  flat = {
    "BMI": bmi,
    "Gender": float(_GENDER_MAP.get(s2["gender"], 0)),
    "Age": float(s2["age"]),
    "Ethnicity": float(_ETHNICITY_MAP.get(s2["ethnicity"], 0)),
    "EducationLevel": float(_EDUCATION_MAP.get(s2["education"], 0)),
    
    "SystolicBP": float(sys_bp),
    "DiastolicBP": float(dia_bp),
    "BP_Ratio": bp_ratio,
    "CholesterolTotal": float(chol_t),
    "CholesterolLDL": float(s3["ldl"]),
    "CholesterolHDL": float(chol_h),
    "CholesterolTriglycerides": float(s3["triglycerides"]),
    "Cholesterol_Ratio": chol_ratio,
    
    "MMSE": float(s4["mmse_score"]),
    "FunctionalAssessment": float(s4["functional_score"]),
    "ADL": float(s4["adl_score"]),
    
    "AlcoholConsumption": float(alc),
    "PhysicalActivity": float(pa),
    "DietQuality": float(dq),
    "SleepQuality": float(sq),
    "Lifestyle_Score": lifestyle_score,
  }
  
  for k, v in s6.items():
    # map key names from step6 to predict keys
    key_map = {
      "family_history": "FamilyHistoryAlzheimers",
      "cardiovascular_disease": "CardiovascularDisease",
      "head_injury": "HeadInjury",
      "memory_complaints": "MemoryComplaints",
      "behavioral_problems": "BehavioralProblems",
      "task_difficulty": "DifficultyCompletingTasks",
      "personality_changes": "PersonalityChanges"
    }
    mapped_key = key_map.get(k, k.replace("_", "").title())
    flat[mapped_key] = 1.0 if v else 0.0

  return flat

def predict_alzheimers_risk(form_data):
  # Map to flat schema
  flat_data = _map_prediction(form_data)
  
  # Load features to ensure all are present
  try:
    path = os.path.join(MODELS_DIR, "selected_features.pkl")
    with open(path, "rb") as fh:
      selected_features = pickle.load(fh)
  except:
    selected_features = []

  # Default missing to 0
  for feat in selected_features:
    flat_data.setdefault(feat, 0.0)
    
  result = predict(flat_data)
  
  return {
    "ann_score": result["ann_prob"],
    "nb_score": result["nb_prob"],
    "fuzzy_score": result["fuzzy_score"],
    "fused_score": result["risk_score"],
    "ann_pred": "Positive" if result["ann_prob"] >= 0.5 else "Negative",
    "nb_pred": "Positive" if result["nb_prob"] >= 0.5 else "Negative",
    "fuzzy_pred": "Positive" if result["fuzzy_score"] >= 0.5 else "Negative",
    "fused_pred": result["risk_label"]
  }

def get_risk_interpretation(risk_level, data):
  if risk_level < 0.3:
    return "Your health profile suggests a low risk. Continue your current healthy habits and regular check-ups."
  elif risk_level < 0.7:
    return "Your health profile suggests a moderate risk. Regular cognitive exercises, cardiovascular health management, and a discussion with your doctor are recommended."
  else:
    return "Your health profile indicates a high risk. It is strongly recommended to schedule an appointment with a neurologist or healthcare provider for a professional assessment."

# ---------------------------------------------------------------------------
# Progress Stepper
# ---------------------------------------------------------------------------
def render_stepper():
  current = st.session_state.current_step
  steps = [
    "Body Measurements", "Demographics", "Cardiovascular",
    "Cognitive", "Lifestyle", "Medical History", "Review"
  ]
  
  cols = st.columns(7)
  for i, col in enumerate(cols):
    step_num = i + 1
    with col:
      if step_num < current or step_num in st.session_state.completed_steps:
        icon = ""
        color = "#4ECDC4"
      elif step_num == current:
        icon = "-"
        color = "#00A8A8"
      else:
        icon = "◯"
        color = "#E8EAED"
        
      weight = "bold" if step_num == current else "normal"
      text_color = "#2C3E50" if step_num <= current else "#7F8C8D"
        
      st.markdown(f"""
      <div style="text-align: center; color: {text_color};">
        <div style="font-size: 20px; color: {color};">{icon}</div>
        <div style="font-size: 12px; font-weight: {weight}; margin-top: 4px;">Step {step_num}</div>
      </div>
      """, unsafe_allow_html=True)
      
  pct = int(((current - 1) / 7) * 100) if current <= 7 else 100
  st.markdown(f"<div style='text-align: center; font-size: 12px; color: #7F8C8D; margin-top: 5px; margin-bottom: 10px;'>{pct}% Complete</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Step Renderers & Validators
# ---------------------------------------------------------------------------
def next_step(step_idx):
  st.session_state.step_errors[f"step{step_idx}"] = []
  st.session_state.completed_steps.add(step_idx)
  st.session_state.current_step += 1

def prev_step():
  st.session_state.current_step -= 1

def step_1():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Body Measurements")
  st.markdown("<p style='color: #7F8C8D;'>Please enter your height and weight to calculate your Body Mass Index (BMI).</p>", unsafe_allow_html=True)
  
  col1, col2 = st.columns([1, 1])
  
  with col1:
    st.session_state.form_data["step1"]["height"] = st.number_input("Height (cm) *", 140, 210, st.session_state.form_data["step1"]["height"], key="s1_h")
    st.session_state.form_data["step1"]["weight"] = st.number_input("Weight (kg) *", 30, 150, st.session_state.form_data["step1"]["weight"], key="s1_w")
  
  with col2:
    h = st.session_state.form_data["step1"]["height"]
    w = st.session_state.form_data["step1"]["weight"]
    bmi = w / ((h / 100) ** 2) if h else 0
    
    if bmi < 18.5:
      cat, color, badge = "Underweight", "#5B9BD5", ""
    elif bmi < 25:
      cat, color, badge = "Normal Weight", "#6DC694", ""
    elif bmi < 30:
      cat, color, badge = "Overweight", "#F5A623", ""
    else:
      cat, color, badge = "Obese", "#E74C3C", ""
      
    st.markdown(f"""
    <div style="background-color: #F8F9FA; border-left: 4px solid {color}; border-radius: 8px; padding: 16px; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05); margin-top: 10px;">
      <div style="display: flex; align-items: center; justify-content: space-between;">
        <div>
          <h3 style="margin: 0 0 4px 0; font-size: 16px;"> Body Mass Index</h3>
          <div style="color: #7F8C8D; font-size: 12px;">Maintained weight supports cognitive health.</div>
        </div>
        <div style="text-align: right;">
          <div style="font-size: 36px; font-weight: bold; color: {color}; line-height: 1;">{bmi:.1f}</div>
          <div style="font-size: 14px; color: {color}; font-weight: 600;">{badge} {cat}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
  
  if st.button("Next Step ", key="btn_next_1", type="primary"):
    next_step(1)
    st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

def step_2():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Demographic Information")
  st.markdown("<p style='color: #7F8C8D;'>Please provide your demographic details for accurate risk stratification.</p>", unsafe_allow_html=True)
  
  col1, col2, col3, col4 = st.columns(4)
  with col1:
    gender_opts = ["Male", "Female", "Other"]
    st.session_state.form_data["step2"]["gender"] = st.selectbox("Gender *", gender_opts, index=gender_opts.index(st.session_state.form_data["step2"]["gender"]))
  with col2:
    st.session_state.form_data["step2"]["age"] = st.number_input("Age (years) *", 18, 100, st.session_state.form_data["step2"]["age"])
  with col3:
    eth_opts = ["Caucasian", "African", "Asian", "Hispanic", "Other"]
    st.session_state.form_data["step2"]["ethnicity"] = st.selectbox("Ethnicity *", eth_opts, index=eth_opts.index(st.session_state.form_data["step2"]["ethnicity"]))
  with col4:
    edu_opts = ["<High School", "High School", "Bachelor's", "Master's", "Doctorate"]
    st.session_state.form_data["step2"]["education"] = st.selectbox("Education Level *", edu_opts, index=edu_opts.index(st.session_state.form_data["step2"]["education"]))

  c1, c2, c3 = st.columns([1, 1, 8])
  with c1:
    if st.button(" Back", key="btn_back_2"):
      prev_step()
      st.rerun()
  with c2:
    if st.button("Next ", key="btn_next_2", type="primary"):
      next_step(2)
      st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

def step_3():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Cardiovascular Metrics")
  st.markdown("<p style='color: #7F8C8D;'>Please enter your blood pressure and cholesterol indicators.</p>", unsafe_allow_html=True)
  
  col1, col2, col3 = st.columns(3)
  with col1:
    sys = st.number_input("Systolic BP (mmHg) *", 90, 180, st.session_state.form_data["step3"]["systolic_bp"])
    dia = st.number_input("Diastolic BP (mmHg) *", 60, 120, st.session_state.form_data["step3"]["diastolic_bp"])
  with col2:
    tot = st.number_input("Total Chol (mg/dL) *", 0, 400, st.session_state.form_data["step3"]["total_cholesterol"])
    ldl = st.number_input("LDL Chol (mg/dL) *", 0, 300, st.session_state.form_data["step3"]["ldl"])
  with col3:
    hdl = st.number_input("HDL Chol (mg/dL) *", 0, 150, st.session_state.form_data["step3"]["hdl"])
    tri = st.number_input("Triglycerides (mg/dL) *", 0, 500, st.session_state.form_data["step3"]["triglycerides"])
    
  st.session_state.form_data["step3"].update({"systolic_bp": sys, "diastolic_bp": dia, "total_cholesterol": tot, "ldl": ldl, "hdl": hdl, "triglycerides": tri})
  
  errors = []
  if sys <= dia:
    errors.append("Systolic BP must be greater than Diastolic BP.")
  if ldl + hdl > tot and tot > 0:
    errors.append("LDL + HDL cannot exceed Total Cholesterol.")
    
  for e in errors:
    st.error(f"❌ {e}")
    
  if sys > 140 or dia > 90:
    st.warning(" High blood pressure indicated. Please consult a doctor.")
    
  c1, c2, c3 = st.columns([1, 1, 8])
  with c1:
    if st.button(" Back", key="btn_back_3"):
      prev_step()
      st.rerun()
  with c2:
    if st.button("Next ", key="btn_next_3", type="primary", disabled=len(errors)>0):
      next_step(3)
      st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

def step_4():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Cognitive Assessment Scores")
  st.markdown("<p style='color: #7F8C8D;'>Please input the results of recent cognitive evaluations.</p>", unsafe_allow_html=True)
  
  col1, col2, col3 = st.columns(3)
  with col1:
    st.session_state.form_data["step4"]["mmse_score"] = st.number_input("MMSE Score (0–30) *", 0, 30, st.session_state.form_data["step4"]["mmse_score"], help="Mini-Mental State Examination")
  with col2:
    st.session_state.form_data["step4"]["functional_score"] = st.number_input("Functional Assessment Score (0–10) *", 0, 10, st.session_state.form_data["step4"]["functional_score"])
  with col3:
    st.session_state.form_data["step4"]["adl_score"] = st.number_input("Activities of Daily Living (0–10) *", 0, 10, st.session_state.form_data["step4"]["adl_score"])

  c1, c2, c3 = st.columns([1, 1, 8])
  with c1:
    if st.button(" Back", key="btn_back_4"):
      prev_step()
      st.rerun()
  with c2:
    if st.button("Next ", key="btn_next_4", type="primary"):
      next_step(4)
      st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

def step_5():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Lifestyle Factors")
  st.markdown("<p style='color: #7F8C8D;'>Please quantify your weekly habits and lifestyle metrics.</p>", unsafe_allow_html=True)
  
  col1, col2, col3, col4 = st.columns(4)
  with col1:
    st.session_state.form_data["step5"]["alcohol_consumption"] = st.number_input("Alcohol (units/week) *", 0, 20, st.session_state.form_data["step5"]["alcohol_consumption"])
  with col2:
    st.session_state.form_data["step5"]["physical_activity"] = st.number_input("Activity (hrs/week) *", 0, 20, st.session_state.form_data["step5"]["physical_activity"])
  with col3:
    st.session_state.form_data["step5"]["diet_quality"] = st.number_input("Diet Quality Score *", 0, 10, st.session_state.form_data["step5"]["diet_quality"])
  with col4:
    st.session_state.form_data["step5"]["sleep_quality"] = st.number_input("Sleep Quality Score *", 4, 10, st.session_state.form_data["step5"]["sleep_quality"])

  c1, c2, c3 = st.columns([1, 1, 8])
  with c1:
    if st.button(" Back", key="btn_back_5"):
      prev_step()
      st.rerun()
  with c2:
    if st.button("Next ", key="btn_next_5", type="primary"):
      next_step(5)
      st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

def step_6():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Medical History")
  st.markdown("<p style='color: #7F8C8D;'>Please indicate any pre-existing medical conditions or documented symptoms.</p>", unsafe_allow_html=True)
  
  col1, col2, col3 = st.columns(3)
  s6 = st.session_state.form_data["step6"]
  with col1:
    s6["smoking"] = st.checkbox("Smoking", value=s6["smoking"])
    s6["family_history"] = st.checkbox("Family History of Alzheimer's", value=s6["family_history"])
    s6["cardiovascular_disease"] = st.checkbox("Cardiovascular Disease", value=s6["cardiovascular_disease"])
    s6["diabetes"] = st.checkbox("Diabetes", value=s6["diabetes"])
    s6["depression"] = st.checkbox("Depression", value=s6["depression"])
  with col2:
    s6["head_injury"] = st.checkbox("History of Head Injury", value=s6["head_injury"])
    s6["hypertension"] = st.checkbox("Hypertension", value=s6["hypertension"])
    s6["memory_complaints"] = st.checkbox("Memory Complaints", value=s6["memory_complaints"])
    s6["behavioral_problems"] = st.checkbox("Behavioral Problems", value=s6["behavioral_problems"])
    s6["confusion"] = st.checkbox("Confusion", value=s6["confusion"])
  with col3:
    s6["disorientation"] = st.checkbox("Disorientation", value=s6["disorientation"])
    s6["personality_changes"] = st.checkbox("Personality Changes", value=s6["personality_changes"])
    s6["task_difficulty"] = st.checkbox("Difficulty Completing Tasks", value=s6["task_difficulty"])
    s6["forgetfulness"] = st.checkbox("Forgetfulness", value=s6["forgetfulness"])

  c1, c2, c3 = st.columns([1, 1, 8])
  with c1:
    if st.button(" Back", key="btn_back_6"):
      prev_step()
      st.rerun()
  with c2:
    if st.button("Next ", key="btn_next_6", type="primary"):
      next_step(6)
      st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

def step_7():
  st.markdown('<div class="step-card">', unsafe_allow_html=True)
  st.markdown("## Final Review & Analysis")
  st.markdown("<p style='color: #7F8C8D;'>Please review the information provided before initiating the predictive analysis.</p>", unsafe_allow_html=True)
  
  st.success("All steps completed successfully. Your data is ready for analysis.")
  
  st.markdown("""
  <div style="background-color: #FEF3CD; border-left: 4px solid #F5A623; padding: 12px 16px; border-radius: 4px; margin: 20px 0; font-size: 14px;">
    <strong> Medical Disclaimer:</strong> This assessment tool provides educational information only 
    and is <strong>NOT</strong> a substitute for professional medical advice, diagnosis, or treatment. 
    Please consult a healthcare provider for any concerns about your health.
  </div>
  """, unsafe_allow_html=True)
  
  agreed = st.checkbox("I have read and understood the medical disclaimer. I acknowledge this is not a diagnostic tool.")
  st.write("")
  
  c1, c2, c3 = st.columns([1, 3, 1])
  with c1:
    if st.button(" Back", key="btn_back_7"):
      prev_step()
      st.rerun()
  with c2:
    if st.button(" Predict Alzheimer's Risk", key="predict_btn", type="primary", use_container_width=True, disabled=not agreed):
      st.session_state.show_results = False
      
      with st.spinner(""):
        st.markdown("""
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 60px 20px; text-align: center;">
          <div style="width: 50px; height: 50px; border: 4px solid #E8EAED; border-top: 4px solid #4ECDC4; border-radius: 50%; animation: spin 1s linear infinite; margin-bottom: 20px;"></div>
          <h2 style="color: #2C3E50; margin: 0 0 10px 0;"> Analyzing Your Health Profile</h2>
          <p style="color: #7F8C8D; font-size: 14px; margin: 0;">Running 4 AI models (ANN, Naïve Bayes, Fuzzy System, Ensemble Fusion)</p>
          <div style="margin-top: 20px; font-size: 12px; color: #7F8C8D;"> This typically takes 2–5 seconds...</div>
        </div>
        """, unsafe_allow_html=True)
        time.sleep(2.5) # Simulate processing time for UX
        
        try:
          results = predict_alzheimers_risk(st.session_state.form_data)
          st.session_state.prediction_results = results
          st.session_state.show_results = True
          st.rerun()
        except Exception as e:
          st.error(f" Prediction failed: {str(e)}. Please check model artifacts or try again.")
  st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Results Page
# ---------------------------------------------------------------------------
def render_results():
  results = st.session_state.prediction_results
  risk_level = results["fused_score"]
  
  if risk_level < 0.3:
    diagnosis, color, badge = "Low Risk", "#6DC694", ""
  elif risk_level < 0.7:
    diagnosis, color, badge = "Medium Risk", "#F5A623", ""
  else:
    diagnosis, color, badge = "High Risk", "#E74C3C", ""
    
  st.markdown(f"""
  <div style="background-color: #F8F9FA; border-left: 4px solid {color}; border-radius: 8px; padding: 24px; margin-bottom: 24px;">
    <h2 style="color: {color}; margin: 0 0 16px 0;">{badge} {diagnosis}</h2>
    <div style="font-size: 18px; color: #2C3E50; margin-bottom: 12px;"><strong>Overall Alzheimer's Risk: {risk_level*100:.1f}%</strong></div>
    <div style="height: 12px; background-color: #E8EAED; border-radius: 6px; overflow: hidden; margin-bottom: 16px;">
      <div style="height: 100%; background: linear-gradient(to right, #6DC694 0%, #F5A623 50%, #E74C3C 100%); width: {risk_level*100}%; transition: width 1s ease-out;"></div>
    </div>
    <div style="color: #555; font-size: 14px; line-height: 1.6;">
      <strong>Interpretation:</strong><br>
      {get_risk_interpretation(risk_level, st.session_state.form_data)}
    </div>
  </div>
  """, unsafe_allow_html=True)
  
  # 4 Model Breakdown Cards
  models = [
    {"name": "ANN", "icon": "", "score": results["ann_score"], "prediction": results["ann_pred"]},
    {"name": "Naïve Bayes", "icon": "", "score": results["nb_score"], "prediction": results["nb_pred"]},
    {"name": "Fuzzy System", "icon": "", "score": results["fuzzy_score"], "prediction": results["fuzzy_pred"]},
    {"name": "Ensemble", "icon": "", "score": results["fused_score"], "prediction": results["fused_pred"]},
  ]

  cols = st.columns(4)
  for col, model in zip(cols, models):
    with col:
      score = model["score"]
      mcolor = "#6DC694" if score < 0.3 else "#F5A623" if score < 0.7 else "#E74C3C"
      st.markdown(f"""
      <div class="model-card" style="background-color: #F8F9FA; border-radius: 12px; padding: 16px; text-align: center; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);">
        <div style="font-size: 28px; margin-bottom: 8px;">{model['icon']}</div>
        <h4 style="margin: 0 0 12px 0; color: #2C3E50;">{model['name']}</h4>
        <div style="font-size: 24px; font-weight: bold; color: {mcolor};">{score:.3f}</div>
        <div style="font-size: 12px; color: #7F8C8D; margin-bottom: 12px;">Risk Score</div>
        <div style="height: 6px; background-color: #E8EAED; border-radius: 3px; overflow: hidden; margin-bottom: 12px;">
          <div style="height: 100%; background-color: {mcolor}; width: {score*100}%;"></div>
        </div>
        <div style="font-size: 13px; color: {mcolor}; font-weight: 600;">{model['prediction']}</div>
      </div>
      """, unsafe_allow_html=True)
      
  st.write("")
  
  # Radar Chart
  models_names = ["ANN", "Naïve Bayes", "Fuzzy System", "Fused Score"]
  scores = [results["ann_score"] * 100, results["nb_score"] * 100, results["fuzzy_score"] * 100, results["fused_score"] * 100]

  fig = go.Figure(data=go.Scatterpolar(
    r=scores, theta=models_names, fill='toself', name='Risk Score',
    line=dict(color='#4ECDC4', width=2), fillcolor='rgba(78, 205, 196, 0.25)',
    hovertemplate='<b>%{theta}</b><br>Score: %{r:.1f}%<extra></extra>'
  ))
  fig.add_trace(go.Scatterpolar(
    r=[70, 70, 70, 70], theta=models_names, fill='toself', name='High Risk Threshold',
    line=dict(color='#E74C3C', width=2, dash='dash'), fillcolor='rgba(231, 76, 60, 0.05)',
  ))
  fig.update_layout(
    title="Model Consensus: How AI Models Evaluate Your Risk",
    title_font_size=16, title_font_color='#2C3E50',
    polar=dict(
      radialaxis=dict(visible=True, range=[0, 100], ticksuffix='%', tickfont=dict(size=12)),
      angularaxis=dict(tickfont=dict(size=13))
    ),
    font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto", size=12),
    showlegend=True, hovermode='closest', height=500,
    margin=dict(l=80, r=80, t=80, b=80),
  )
  st.plotly_chart(fig, use_container_width=True)
  
  # Details Expander
  with st.expander(" View Detailed Technical Scores"):
    st.dataframe({
      "Model": ["ANN", "Naïve Bayes", "Fuzzy System", "Fused Score"],
      "Score": [f"{results['ann_score']:.4f}", f"{results['nb_score']:.4f}", f"{results['fuzzy_score']:.4f}", f"{results['fused_score']:.4f}"],
      "Prediction": [results['ann_pred'], results['nb_pred'], results['fuzzy_pred'], results['fused_pred']],
    }, use_container_width=True)
    
  # Recommendations
  if risk_level < 0.3:
    recs = ["- Continue current healthy habits—you're doing great!", "- Schedule annual cognitive health check-ups", "- Maintain 150 min/week moderate physical activity", "- Keep a balanced diet rich in antioxidants"]
  elif risk_level < 0.7:
    recs = ["- Consider lifestyle modifications (diet, exercise, sleep)", "- Schedule an appointment with your healthcare provider", "- Increase cognitive exercises (puzzles, reading, learning)", "- Monitor cardiovascular health closely"]
  else:
    recs = [" Schedule an urgent appointment with a neurologist", " Discuss family history of Alzheimer's with your doctor", " Consider cognitive screening tests (MRI, PET scan)", " Implement aggressive lifestyle modifications"]
    
  st.markdown(f"""
  <div style="background-color: #F0F8FF; border-left: 4px solid #5B9BD5; border-radius: 8px; padding: 20px; margin-top: 32px;">
    <h3 style="color: #2C3E50; margin-top: 0;">Note: Recommendations Based on Your Profile</h3>
    <ul style="color: #555; line-height: 1.8; margin: 12px 0;">
      {''.join([f'<li>{r}</li>' for r in recs])}
    </ul>
    <hr style="border: none; border-top: 1px solid #E8EAED; margin: 16px 0;">
    <p style="color: #7F8C8D; font-size: 13px; margin: 0;">
      <strong>Resources:</strong> 
      <a href="https://www.alz.org/" target="_blank" style="color: #5B9BD5;">Alzheimer's Association</a> | 
      <a href="https://www.nia.nih.gov/health/alzheimers" target="_blank" style="color: #5B9BD5;">NIH Alzheimer's Info</a>
    </p>
  </div>
  """, unsafe_allow_html=True)
  
  st.write("")
  st.write("")
  
  col1, col2, col3 = st.columns([1, 1, 1])
  with col2:
    if st.button(" Start New Assessment", key="start_over_btn", use_container_width=True):
      keys_to_clear = ["current_step", "form_data", "completed_steps", "step_errors", "prediction_results", "show_results"]
      for key in keys_to_clear:
        if key in st.session_state:
          del st.session_state[key]
      st.rerun()

# ---------------------------------------------------------------------------
# Main App Structure
# ---------------------------------------------------------------------------
def main():
  # 1. Heading
  st.markdown("<h1 style='margin:0; padding:0; line-height:1.2; text-align: center;'>Alzheimer's Risk Assessment</h1>", unsafe_allow_html=True)
  st.markdown("<p style='color: #7F8C8D; font-weight: 500; text-align: center; margin-bottom: 5px;'>Predictive Risk Analysis System</p>", unsafe_allow_html=True)
  
  # 2. Stepper
  if not st.session_state.show_results:
    render_stepper()
    st.markdown("<hr style='margin: 10px 0; border: none; border-top: 1px solid #E8EAED;'>", unsafe_allow_html=True)

  # 3. Form Routing or Results
  if st.session_state.show_results:
    render_results()
  else:
    step = st.session_state.current_step
    if step == 1: step_1()
    elif step == 2: step_2()
    elif step == 3: step_3()
    elif step == 4: step_4()
    elif step == 5: step_5()
    elif step == 6: step_6()
    elif step == 7: step_7()

if __name__ == "__main__":
  main()

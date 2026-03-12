"""
frontend/streamlit_app.py
──────────────────────────
Streamlit dashboard for the AI-Driven Clinical Trial Optimization System.

Run with:
  streamlit run frontend/streamlit_app.py
"""

import json
import time
from typing import Dict, Any, Optional

import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

API_URL = "http://localhost:8000"

TASK_LABELS = {
    "success":       "Trial Success",
    "safety_risk":   "Safety Risk",
    "efficacy_risk": "Efficacy Risk",
    "dropout":       "Dropout Risk",
}
TASK_NAMES = list(TASK_LABELS.keys())

RISK_COLORS = {"low": "#2ecc71", "medium": "#f39c12", "high": "#e74c3c"}

SAMPLE_SMILES = {
    "Aspirin":      "CC(=O)Oc1ccccc1C(=O)O",
    "Ibuprofen":    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "Paracetamol":  "CC(=O)Nc1ccc(O)cc1",
    "Caffeine":     "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Custom":       "",
}

SAMPLE_TEXTS = {
    "NSCLC Trial":
        "Inclusion: adults 18-75 with confirmed NSCLC stage IIIB/IV, ECOG ≤ 2. "
        "Exclusion: prior pembrolizumab therapy, active autoimmune disease, renal impairment (GFR < 30).",
    "Diabetes Trial":
        "Adults with type 2 diabetes, HbA1c 7.5-11%. "
        "Exclusion: eGFR < 45, pregnancy, severe hepatic dysfunction.",
    "Custom": "",
}


# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Clinical Trial AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {font-size:2.2rem;font-weight:700;color:#1a1a2e;margin-bottom:0.2rem}
    .sub-header  {font-size:1.0rem;color:#666;margin-bottom:2rem}
    .metric-card {background:#f8f9fa;border-radius:12px;padding:1.2rem;border-left:4px solid}
    .risk-low    {border-color:#2ecc71}
    .risk-med    {border-color:#f39c12}
    .risk-high   {border-color:#e74c3c}
    .result-box  {background:#eaf4fb;border-radius:10px;padding:1.5rem;margin-top:1rem}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🧬 AI-Driven Clinical Trial Optimization</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Multimodal AI prediction of clinical trial success probability</p>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – API status
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ System Status")
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        if resp.status_code == 200:
            h = resp.json()
            st.success(f"API Online ✅\nDevice: `{h.get('device', 'unknown')}`")
        else:
            st.warning("API returned non-200")
    except Exception:
        st.error("API Offline ❌\nMake sure the FastAPI server is running:\n`uvicorn backend.api:app`")

    st.divider()
    st.header("🔬 About")
    st.markdown("""
- **BioGPT** – trial text embeddings
- **RDKit** – molecular fingerprints
- **VAE** – missing data imputation
- **Bayesian GNN** – relational reasoning
- **NFM-MTL** – multi-task prediction
- **Adversarial training** – fairness
    """)
    st.divider()
    n_mc = st.slider("MC Dropout Samples", 5, 100, 20, 5,
                     help="More samples = better uncertainty estimate")


# ─────────────────────────────────────────────────────────────────────────────
# Input form
# ─────────────────────────────────────────────────────────────────────────────

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("📋 Trial Description")
    text_preset = st.selectbox("Load sample text", list(SAMPLE_TEXTS.keys()))
    trial_text  = st.text_area(
        "Eligibility criteria",
        value=SAMPLE_TEXTS[text_preset],
        height=150,
        placeholder="Enter inclusion/exclusion criteria …",
    )

    st.subheader("💊 Drug Molecule (SMILES)")
    mol_preset = st.selectbox("Load sample molecule", list(SAMPLE_SMILES.keys()))
    smiles = st.text_input(
        "SMILES string",
        value=SAMPLE_SMILES[mol_preset],
        placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
    )

with col_right:
    st.subheader("👤 Patient Characteristics")
    c1, c2 = st.columns(2)
    with c1:
        age          = st.slider("Age", 18, 90, 55)
        weight_kg    = st.slider("Weight (kg)", 40, 150, 70)
        height_cm    = st.slider("Height (cm)", 140, 210, 170)
        systolic_bp  = st.slider("Systolic BP", 80, 200, 130)
        diastolic_bp = st.slider("Diastolic BP", 50, 130, 80)
        haemoglobin  = st.slider("Haemoglobin (g/dL)", 6.0, 18.0, 13.5, 0.1)
    with c2:
        creatinine      = st.slider("Creatinine (µmol/L)", 30, 300, 90)
        ecog_score      = st.selectbox("ECOG Score", [0, 1, 2, 3, 4], index=0)
        prior_therapies = st.number_input("Prior therapies", 0, 10, 0)
        has_diabetes    = st.checkbox("Diabetes")
        has_hypertension = st.checkbox("Hypertension")
        has_cardiac     = st.checkbox("Cardiac disease")
        demo_group      = st.selectbox("Demographic group", [0, 1],
                                       format_func=lambda x: f"Group {'A (majority)' if x==0 else 'B (minority)'}")


# ─────────────────────────────────────────────────────────────────────────────
# Predict button
# ─────────────────────────────────────────────────────────────────────────────

st.divider()
predict_btn = st.button("🚀 Run Prediction", type="primary", use_container_width=True)

if predict_btn:
    if not trial_text.strip():
        st.error("Please enter trial eligibility text.")
        st.stop()
    if not smiles.strip():
        st.error("Please enter a SMILES string.")
        st.stop()

    payload = {
        "trial_text": trial_text,
        "smiles":     smiles,
        "n_mc_samples": n_mc,
        "patient_data": {
            "age":               age,
            "weight_kg":         weight_kg,
            "height_cm":         height_cm,
            "systolic_bp":       systolic_bp,
            "diastolic_bp":      diastolic_bp,
            "haemoglobin":       haemoglobin,
            "creatinine":        creatinine,
            "ecog_score":        ecog_score,
            "has_diabetes":      has_diabetes,
            "has_hypertension":  has_hypertension,
            "has_cardiac":       has_cardiac,
            "prior_therapies":   prior_therapies,
            "demographic_group": demo_group,
        },
    }

    with st.spinner("Running multimodal AI analysis …"):
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
            if resp.status_code != 200:
                st.error(f"API Error {resp.status_code}: {resp.text}")
                st.stop()
            result: Dict[str, Any] = resp.json()
        except Exception as e:
            st.error(f"Could not reach API: {e}")
            st.stop()

    # ── Results ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader(f"🔎 Results — Trial ID: `{result['trial_id']}`")

    # Top metrics row
    m1, m2, m3, m4 = st.columns(4)
    success_pct = result["success_probability"] * 100
    unc_pct     = result["uncertainty_score"] * 100

    with m1:
        st.metric("✅ Success Probability", f"{success_pct:.1f}%",
                  delta=f"±{unc_pct:.1f}% uncertainty")
    with m2:
        safety = result["tasks"]["safety_risk"]
        st.metric("⚠️ Safety Risk",
                  f"{safety['probability']*100:.1f}%",
                  delta=safety["risk_level"].upper(),
                  delta_color="inverse" if safety["risk_level"] == "low" else "normal")
    with m3:
        eff = result["tasks"]["efficacy_risk"]
        st.metric("💊 Efficacy Risk",
                  f"{eff['probability']*100:.1f}%",
                  delta=eff["risk_level"].upper(),
                  delta_color="inverse" if eff["risk_level"] == "low" else "normal")
    with m4:
        dr = result["tasks"]["dropout"]
        st.metric("🚪 Dropout Risk",
                  f"{dr['probability']*100:.1f}%",
                  delta=dr["risk_level"].upper(),
                  delta_color="inverse" if dr["risk_level"] == "low" else "normal")

    # Charts
    chart_col, gauge_col = st.columns([2, 1])

    with chart_col:
        # Radar / bar of all tasks
        task_names  = [TASK_LABELS[k] for k in TASK_NAMES]
        task_probs  = [result["tasks"][k]["probability"] * 100 for k in TASK_NAMES]
        task_uncs   = [result["tasks"][k]["uncertainty"]  * 100 for k in TASK_NAMES]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=task_names, y=task_probs,
            error_y=dict(type="data", array=task_uncs, visible=True),
            marker_color=["#3498db", "#e74c3c", "#e67e22", "#9b59b6"],
            name="Probability",
        ))
        fig_bar.update_layout(
            title="Task Predictions with Uncertainty",
            yaxis_title="Probability (%)",
            yaxis_range=[0, 100],
            plot_bgcolor="white",
            height=320,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with gauge_col:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=success_pct,
            delta={"reference": 50, "increasing": {"color": "green"}},
            gauge={
                "axis":  {"range": [0, 100]},
                "bar":   {"color": "#3498db"},
                "steps": [
                    {"range": [0, 33],  "color": "#fadbd8"},
                    {"range": [33, 66], "color": "#fdebd0"},
                    {"range": [66, 100],"color": "#d5f5e3"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 3},
                    "value": 50,
                },
            },
            title={"text": "Success<br>Probability (%)"},
        ))
        fig_gauge.update_layout(height=320)
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Fairness & metadata
    info_col, raw_col = st.columns(2)
    with info_col:
        if result["fairness_flag"]:
            st.warning("⚠️ **Fairness Alert**: Potential demographic bias detected. "
                       "Results for this demographic group may be less reliable.")
        else:
            st.success("✅ **Fairness Check**: No significant demographic bias detected.")
        st.info(f"⏱️ Processing time: {result['processing_time_ms']:.1f} ms  |  "
                f"Model: v{result['model_version']}  |  "
                f"MC samples: {n_mc}")

    with raw_col:
        with st.expander("📄 Raw API Response"):
            st.json(result)
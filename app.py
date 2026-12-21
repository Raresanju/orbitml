# app.py - Legacy Streamlit UI

import sys
from pathlib import Path

# Add backend to path for importing shared models
sys.path.insert(0, str(Path(__file__).parent / "backend"))

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import torch
import joblib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from backend.pipeline.fetch import fetch_gp_json_safe
from backend.pipeline.parse import parse_gp_json_to_tles
from backend.pipeline.propagate import propagate_sats
from backend.pipeline.features import compute_features
from backend.pipeline.labels import add_labels
from backend.models.model_architectures import TransformerRegressor, LSTMRegressor

st.set_page_config(page_title="Orbital Debris Risk AI", layout="wide", initial_sidebar_state="expanded")

# Astronomy theme
st.markdown("""
<style>
/* ===== Headings ===== */
h1 {
    color: #6ddcff !important;
    text-shadow: 0 0 20px rgba(109, 220, 255, 0.6) !important;
    font-weight: 900 !important;
}

h2, h3 {
    color: #9fe9ff !important;
    text-shadow: 0 0 10px rgba(159, 233, 255, 0.4) !important;
}

/* ===== Text ===== */
p, span, label, td {
    color: #e8f1ff !important;
}

/* ===== Buttons ===== */
.stButton > button {
    background: linear-gradient(135deg, #00c6ff, #0072ff) !important;
    color: white !important;
    border: 2px solid #0072ff !important;
    font-weight: bold !important;
    box-shadow: 0 0 25px rgba(0, 150, 255, 0.8) !important;
}

.stButton > button:hover {
    box-shadow: 0 0 45px rgba(0, 150, 255, 1) !important;
}
</style>
""", unsafe_allow_html=True)


MODELS_DIR = Path(__file__).parent / "backend" / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURE_COLS = [
    "speed", "altitude", "nearest_dist", "local_density",
    "rel_speed", "t_ca", "d_ca"
]

# -----------------------------
# Load model (cached)
# -----------------------------
@st.cache_resource
def load_model(model_type):
    if model_type == "Transformer":
        path = MODELS_DIR / "transformer_severity.pt"
        if not path.exists():
            raise RuntimeError("Transformer model not found. Train it first.")
        model = TransformerRegressor(input_dim=len(FEATURE_COLS))
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        return model

    if model_type == "RandomForest":
        path = MODELS_DIR / "rf_severity.pkl"
        if not path.exists():
            raise RuntimeError("RF model not found.")
        return joblib.load(path)

    if model_type == "GradientBoosting":
        path = MODELS_DIR / "gbr_severity.pkl"
        if not path.exists():
            raise RuntimeError("GBR model not found.")
        return joblib.load(path)

    raise ValueError("Unknown model type")

# -----------------------------
# UI
# -----------------------------
st.title("🛰️ Live Orbital Debris Collision Risk Predictor")

st.markdown("""
Predict collision risks for orbital debris using machine learning ensemble models trained on physics-informed features.
This system integrates SGP4 orbital propagation with deep learning to identify dangerous conjunction events.
""")

st.markdown("**How to use:** Configure simulation parameters in the sidebar and click 'Run Live Risk Analysis' to begin.")

st.sidebar.header("Simulation Settings")

model_choice = st.sidebar.selectbox("Select Model", ["Transformer", "RandomForest", "GradientBoosting"])
hours_ahead = st.sidebar.slider("Propagation horizon (hours)", 6, 48, 24, step=6)
step_minutes = st.sidebar.selectbox("Time step (minutes)", [10, 20, 30, 60], index=2)
neighbor_radius = st.sidebar.slider("Neighbor radius (km)", 10, 200, 50, step=10)

run_button = st.sidebar.button("🚨 Run Live Risk Analysis")

# -----------------------------
# Main logic
# -----------------------------
if run_button:
    with st.spinner("Fetching GP data (cache-aware)..."):
        gp_json = fetch_gp_json_safe()

    with st.spinner("Parsing TLEs..."):
        sats_all = parse_gp_json_to_tles(gp_json)

    if not sats_all:
        st.error("No satellites parsed.")
        st.stop()

    sats = sats_all

    with st.spinner("Building time grid..."):
        start = datetime.utcnow()
        n_steps = int((hours_ahead * 60) / step_minutes)
        times = [start + timedelta(minutes=step_minutes * i) for i in range(n_steps)]

    with st.spinner("Propagating orbits..."):
        prop, name_map = propagate_sats(sats, times)

    rows = []
    for _, recs in prop.items():
        for r in recs:
            rows.append(r)

    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        st.error("Propagation produced no data.")
        st.stop()

    with st.spinner("Computing physics-informed features..."):
        feat_df = compute_features(raw_df, neighbor_radius_km=neighbor_radius)

    with st.spinner("Adding labels / risk metrics..."):
        feat_df = add_labels(feat_df, miss_dist_km=5.0, horizon_sec=6*3600)

    feat_df_model = feat_df.copy()
    feat_df_model[FEATURE_COLS] = feat_df_model[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Build sequences for inference
    seq_len = 8
    X_list = []
    meta_list = []

    for obj_id, g in feat_df_model.sort_values("time").groupby("object_id"):
        feats = g[FEATURE_COLS].values
        if len(g) < seq_len:
            continue

        for i in range(len(g) - seq_len + 1):
            X_seq = feats[i:i+seq_len]
            X_list.append(X_seq)
            meta_list.append({
                "object_id": obj_id,
                "sat_name": name_map.get(obj_id, "Unknown"),
                "time": g.iloc[i+seq_len-1]["time"],
                "altitude": g.iloc[i+seq_len-1]["altitude"],
                "nearest_dist": g.iloc[i+seq_len-1]["nearest_dist"],
                "rel_speed": g.iloc[i+seq_len-1]["rel_speed"],
                "is_high_risk": int(g.iloc[i+seq_len-1]["is_high_risk"])
            })

    if not X_list:
        st.error("Not enough data for sequences.")
        st.stop()

    X = np.array(X_list)
    model = load_model(model_choice)

    # Predict
    if model_choice == "Transformer":
        X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            preds = model(X_t).cpu().numpy()
    else:
        X_flat = X.reshape(X.shape[0], -1)
        preds = model.predict(X_flat)

    results_df = pd.DataFrame(meta_list)
    results_df["predicted_severity"] = preds

    # -----------------------------
    # Alerts
    # -----------------------------
    st.subheader("🚨 High-Risk Alerts")
    alerts = results_df[(results_df["predicted_severity"] > np.percentile(results_df["predicted_severity"], 95))]
    if len(alerts) == 0:
        st.info("No high-risk alerts in current window.")
    else:
        st.warning(f"{len(alerts)} potential high-risk events detected.")
        st.dataframe(alerts.sort_values("predicted_severity", ascending=False).head(20))

    # -----------------------------
    # Summary Views
    # -----------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top High-Risk Objects (by predicted severity)")
        top_k = results_df.sort_values("predicted_severity", ascending=False).head(20)
        display_cols = ["sat_name", "predicted_severity", "altitude", "nearest_dist", "rel_speed", "is_high_risk"]
        st.dataframe(top_k[[c for c in display_cols if c in top_k.columns]])

    with col2:
        st.subheader("High-Risk Classification Counts")
        st.bar_chart(results_df["is_high_risk"].value_counts())

    st.subheader("Predicted Severity Distribution")
    st.bar_chart(results_df["predicted_severity"])

    st.caption("Data source: CelesTrak GP (cached, max one fetch per 2 hours)")

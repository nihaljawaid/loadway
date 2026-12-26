"""Interactive Streamlit demo for LOADWAY Fare Prediction (Week 3 Final CCP).

Run:
    pip install streamlit
    streamlit run app.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src import explain as EX

MODEL_PATH = Path(__file__).resolve().parent / "models" / "loadway_final_model.joblib"

st.set_page_config(page_title="LOADWAY Fair-Fare Estimator", page_icon="🚚", layout="centered")
st.title("LOADWAY Fair-Fare Estimator")
st.caption("Week 3 Final CCP Demo · Synthetic Data Only · NUTECH Dept. of Software Engineering")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python run_final_pipeline.py` first.")
    st.stop()

art = joblib.load(MODEL_PATH)
col1, col2 = st.columns(2)
with col1:
    vehicle = st.selectbox("Vehicle type", art["known_vehicles"], index=3)
    distance = st.number_input("Distance (km)", min_value=1.0, max_value=3000.0, value=300.0, step=10.0)
with col2:
    unknown_wt = st.checkbox("Weight unknown (auto-impute per vehicle median)")
    weight = st.number_input("Load weight (kg)", min_value=50.0, max_value=60000.0,
                             value=6000.0, step=250.0, disabled=unknown_wt)
    bdate = st.date_input("Booking date", value=pd.Timestamp("2025-11-15").date())

wt_val = np.nan if unknown_wt else float(weight)
row = pd.DataFrame([{
    "trip_id": "DEMO", "date": pd.to_datetime(bdate),
    "origin": "N/A", "destination": "N/A",
    "vehicle_type": vehicle, "cargo_type": "General Goods",
    "distance_km": float(distance), "weight_kg": wt_val,
}])

warns = EX.validate_booking_input(float(distance), wt_val, vehicle, art["known_vehicles"])
res = EX.explain_single_booking(art["model"], row)

for w in warns:
    st.warning(w)

fare = res["predicted_fare_pkr"]
m1, m2, m3 = st.columns(3)
m1.metric("Suggested Fair Fare", f"PKR {fare:,.0f}")
m2.metric("Low Bound (−15%)", f"PKR {fare * 0.85:,.0f}")
m3.metric("High Bound (+15%)", f"PKR {fare * 1.15:,.0f}")

st.subheader("Why this price?")
st.write(f"Baseline typical booking: **PKR {res['base_typical_fare_pkr']:,.0f}** · "
         f"Model: **{art['model_name']}** (Test MAPE: {art['test_mape_pct']:.2f}%)")
bdf = pd.DataFrame(res["breakdown"])[["factor", "multiplier", "pct_vs_typical"]]
bdf.columns = ["Factor", "Multiplier (×)", "Effect vs Typical (%)"]
st.dataframe(bdf, use_container_width=True, hide_index=True)

st.info("Privacy note: Pickup/drop-off city labels and cargo type are intentionally excluded — "
        "neither improved accuracy in Week 2/3 ablation, reducing location exposure.")

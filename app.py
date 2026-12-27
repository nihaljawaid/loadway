"""LOADWAY — Enterprise Freight Dispatch & Fair-Fare Bidding Platform.

Minimalist black (#0A0A0A) and signature orange (#FC8B00) interface with zero
emoji icons, powered live by the trained Ridge+ W3 model artifact.

Run:
    streamlit run app.py
"""
import base64
import random
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src import explain as EX

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "loadway_final_model.joblib"
ICON_PATH = APP_DIR / "assets" / "loadway_icon.png"

ORANGE = "#FC8B00"
ORANGE_HOVER = "#E07B00"
BLACK = "#0A0A0A"
SURFACE = "#121212"
SURFACE_2 = "#181818"
BORDER = "#262626"
TEXT = "#F5F5F5"
MUTED = "#9CA3AF"
DIM = "#6B7280"

GREEN_TEXT = "#4ADE80"
GREEN_BG = "rgba(34, 197, 94, 0.14)"
GREEN_BD = "rgba(34, 197, 94, 0.35)"
AMBER_TEXT = "#FBBF24"
AMBER_BG = "rgba(245, 158, 11, 0.14)"
AMBER_BD = "rgba(245, 158, 11, 0.35)"
RED_TEXT = "#F87171"
RED_BG = "rgba(239, 68, 68, 0.14)"
RED_BD = "rgba(239, 68, 68, 0.35)"

CITIES = [
    "Lahore", "Islamabad", "Rawalpindi", "Karachi", "Faisalabad",
    "Multan", "Peshawar", "Quetta", "Sialkot", "Hyderabad",
]

CARGO_TYPES = [
    "General Goods", "Food & Grocery", "Construction Material",
    "Machinery", "Textile", "Furniture", "Agricultural Produce", "Electronics",
]

VEHICLE_META = {
    "Suzuki Pickup":     {"cap": "1,000 kg max",  "short": "Pickup",     "default_wt": 700},
    "Shehzore":          {"cap": "3,000 kg max",  "short": "Shehzore",   "default_wt": 1800},
    "Mazda":             {"cap": "5,000 kg max",  "short": "Mazda",      "default_wt": 3200},
    "6-Wheeler Truck":   {"cap": "10,000 kg max", "short": "6-Wheeler",  "default_wt": 6000},
    "10-Wheeler Truck":  {"cap": "20,000 kg max", "short": "10-Wheeler", "default_wt": 12000},
    "Trailer":           {"cap": "30,000 kg max", "short": "Trailer",    "default_wt": 20000},
}

DRIVER_POOL = [
    {"name": "Muhammad Usman", "rating": "4.9", "trips": 312, "eta": 8,  "plate": "LEA-4821", "note": "Flatbed body, tarp & straps"},
    {"name": "Tariq Mahmood",  "rating": "4.8", "trips": 247, "eta": 11, "plate": "ISB-9104", "note": "Covered container, GPS tracked"},
    {"name": "Imran Qureshi",  "rating": "4.7", "trips": 189, "eta": 14, "plate": "RWP-3357", "note": "Heavy lashing, experienced crew"},
    {"name": "Bilal Ahmed",    "rating": "4.9", "trips": 428, "eta": 6,  "plate": "FSD-7742", "note": "Express highway dispatch"},
]

st.set_page_config(
    page_title="LOADWAY — Freight Fair-Fare Platform",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


def img_to_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def round_pkr(val: float, step: int = 100) -> int:
    return max(500, int(round(val / step) * step))


def fare_status(offer: float, fair: float):
    diff_pct = (offer - fair) / fair * 100.0
    if diff_pct < -15.0:
        return "BELOW RANGE", RED_TEXT, RED_BG, RED_BD, "Drivers are likely to counter higher", diff_pct
    if diff_pct < -5.0:
        return "SLIGHTLY LOW", AMBER_TEXT, AMBER_BG, AMBER_BD, "Below estimate; response may be slower", diff_pct
    if diff_pct <= 15.0:
        return "FAIR OFFER", GREEN_TEXT, GREEN_BG, GREEN_BD, "Within recommended 15% market band", diff_pct
    return "ABOVE ESTIMATE", GREEN_TEXT, GREEN_BG, GREEN_BD, "Strong incentive for rapid dispatch", diff_pct


def generate_driver_offers(customer_offer: int, fair_fare: int, seed_val: int):
    rng = random.Random(seed_val)
    if customer_offer > fair_fare * 1.12:
        targets = [
            round_pkr(fair_fare * 0.99),
            round_pkr(customer_offer),
            round_pkr(fair_fare * 1.04),
            round_pkr(customer_offer * 1.03),
        ]
    else:
        targets = [
            round_pkr(customer_offer),
            round_pkr(max(customer_offer, fair_fare * rng.uniform(0.98, 1.03))),
            round_pkr(max(customer_offer * 1.04, fair_fare * rng.uniform(1.04, 1.09))),
            round_pkr(max(customer_offer * 1.08, fair_fare * rng.uniform(1.10, 1.16))),
        ]
    return [
        {
            "id": f"DRV-{i+1}",
            "name": drv["name"],
            "rating": drv["rating"],
            "trips": drv["trips"],
            "eta": drv["eta"],
            "plate": drv["plate"],
            "note": drv["note"],
            "fare": int(bid),
            "status": "pending",
            "source": "sim",
        }
        for i, (drv, bid) in enumerate(zip(DRIVER_POOL, targets))
    ]


# ------------------------------------------------------------------
# Executive Black & Orange CSS — Clean Typography, Zero Emojis
# ------------------------------------------------------------------
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: {TEXT};
  }}
  .stApp {{
    background-color: {BLACK};
  }}
  .block-container {{
    max-width: 1120px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
  }}

  /* Hide Streamlit chrome */
  #MainMenu, footer, header {{ visibility: hidden; height: 0; }}

  /* Typography */
  h1, h2, h3, h4, h5, h6 {{
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
  }}
  label, div[data-testid="stWidgetLabel"] p, .stCheckbox label p {{
    color: #D4D4D8 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em;
  }}
  .lw-kicker {{
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {ORANGE};
    margin: 0 0 6px 0;
  }}
  .lw-sec-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 10px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid {BORDER};
  }}

  /* Minimalist Top Header */
  .lw-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 20px;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 4px solid {ORANGE};
    border-radius: 12px;
    margin-bottom: 20px;
  }}
  .lw-brand {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .lw-logo {{
    width: 44px;
    height: 44px;
    border-radius: 8px;
    display: block;
  }}
  .lw-wordmark {{
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    color: #FFFFFF;
    line-height: 1.05;
  }}
  .lw-subtitle {{
    font-size: 0.76rem;
    color: {MUTED};
    margin-top: 2px;
    font-weight: 500;
  }}
  .lw-header-right {{
    display: flex;
    align-items: center;
    gap: 18px;
  }}
  .lw-stat {{
    text-align: right;
  }}
  .lw-stat-label {{
    font-size: 0.65rem;
    color: {DIM};
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
  }}
  .lw-stat-val {{
    font-size: 0.86rem;
    color: #FFFFFF;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .lw-stat-val.accent {{
    color: {ORANGE};
  }}
  .lw-vdiv {{
    width: 1px;
    height: 28px;
    background: {BORDER};
  }}

  /* Cards */
  .lw-panel {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
  }}

  /* Route Summary Bar */
  .lw-route {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 14px 16px;
    display: grid;
    grid-template-columns: 1fr auto 1fr auto;
    align-items: center;
    gap: 14px;
    margin-bottom: 14px;
  }}
  .lw-city-lbl {{
    font-size: 0.63rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: {DIM};
  }}
  .lw-city-val {{
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-top: 2px;
  }}
  .lw-route-arrow {{
    width: 44px;
    height: 1px;
    background: {ORANGE};
    position: relative;
  }}
  .lw-route-arrow::after {{
    content: "";
    position: absolute;
    right: 0;
    top: -3px;
    width: 6px;
    height: 6px;
    border-top: 1.5px solid {ORANGE};
    border-right: 1.5px solid {ORANGE};
    transform: rotate(45deg);
  }}
  .lw-metric-chip {{
    text-align: right;
    padding-left: 14px;
    border-left: 1px solid {BORDER};
  }}

  /* Fair Fare Anchor Panel */
  .lw-estimate {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-top: 3px solid {ORANGE};
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 14px;
  }}
  .lw-est-grid {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .lw-est-price {{
    font-size: 2.35rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.05;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
  }}
  .lw-est-cur {{
    font-size: 1.05rem;
    font-weight: 600;
    color: {ORANGE};
    margin-right: 6px;
    letter-spacing: 0.04em;
  }}
  .lw-est-sub {{
    font-size: 0.80rem;
    color: {MUTED};
    margin-top: 6px;
    font-variant-numeric: tabular-nums;
  }}
  .lw-est-sub b {{
    color: #E5E7EB;
    font-weight: 600;
  }}
  .lw-tag {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    font-variant-numeric: tabular-nums;
  }}

  /* Precision Linear Gauge */
  .lw-gauge {{
    margin-top: 18px;
  }}
  .lw-gauge-track {{
    position: relative;
    height: 6px;
    border-radius: 3px;
    background: #232323;
    overflow: visible;
  }}
  .lw-gauge-band {{
    position: absolute;
    left: 27%;
    width: 46%;
    height: 6px;
    background: rgba(252, 139, 0, 0.32);
    border-left: 1px solid {ORANGE};
    border-right: 1px solid {ORANGE};
  }}
  .lw-gauge-center {{
    position: absolute;
    left: 50%;
    top: -3px;
    width: 2px;
    height: 12px;
    background: #FFFFFF;
    transform: translateX(-50%);
  }}
  .lw-gauge-marker {{
    position: absolute;
    top: -5px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: {ORANGE};
    border: 2.5px solid {BLACK};
    box-shadow: 0 0 0 1.5px {ORANGE};
    transform: translateX(-50%);
  }}
  .lw-gauge-axis {{
    display: flex;
    justify-content: space-between;
    font-size: 0.68rem;
    color: {DIM};
    margin-top: 8px;
    font-variant-numeric: tabular-nums;
  }}

  /* Driver Bid Card */
  .lw-bid {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 15px 18px;
    margin-top: 10px;
    margin-bottom: 6px;
  }}
  .lw-bid.live {{
    border-color: {ORANGE};
    background: #17120A;
  }}
  .lw-bid-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }}
  .lw-bid-left {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex: 1;
  }}
  .lw-initials {{
    width: 40px;
    height: 40px;
    border-radius: 8px;
    background: #1F1F1F;
    border: 1px solid #333333;
    color: {ORANGE};
    font-weight: 800;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    letter-spacing: 0.04em;
  }}
  .lw-bid.live .lw-initials {{
    background: rgba(252,139,0,0.16);
    border-color: {ORANGE};
  }}
  .lw-drv-name {{
    font-size: 0.94rem;
    font-weight: 700;
    color: #FFFFFF;
  }}
  .lw-drv-sub {{
    font-size: 0.74rem;
    color: {MUTED};
    margin-top: 2px;
  }}
  .lw-bid-right {{
    text-align: right;
  }}
  .lw-bid-price {{
    font-size: 1.28rem;
    font-weight: 800;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }}
  .lw-bid-eta {{
    font-size: 0.72rem;
    color: {MUTED};
    margin-top: 2px;
  }}

  /* Confirmed Receipt */
  .lw-receipt {{
    background: {SURFACE};
    border: 1px solid {ORANGE};
    border-left: 4px solid {ORANGE};
    border-radius: 12px;
    padding: 22px 24px;
    margin-bottom: 14px;
  }}
  .lw-ref {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    background: {ORANGE};
    color: {BLACK};
    font-weight: 800;
    font-size: 0.96rem;
    padding: 6px 14px;
    border-radius: 6px;
    letter-spacing: 0.08em;
    display: inline-block;
  }}

  /* Native Controls */
  div.stButton > button[kind="primary"] {{
    background-color: {ORANGE} !important;
    color: #080808 !important;
    border: 1px solid {ORANGE} !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    padding: 0.48rem 0.9rem !important;
    letter-spacing: 0.01em;
  }}
  div.stButton > button[kind="primary"]:hover {{
    background-color: {ORANGE_HOVER} !important;
    border-color: {ORANGE_HOVER} !important;
    color: #000000 !important;
  }}
  div.stButton > button[kind="secondary"] {{
    background-color: {SURFACE_2} !important;
    color: #E5E7EB !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
    padding: 0.45rem 0.7rem !important;
  }}
  div.stButton > button[kind="secondary"]:hover {{
    border-color: {ORANGE} !important;
    color: #FFFFFF !important;
    background-color: #1F170A !important;
  }}

  /* Inputs */
  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div {{
    background-color: {SURFACE_2} !important;
    border-color: #303030 !important;
    border-radius: 8px !important;
    color: #FFFFFF !important;
  }}
  div[data-baseweb="select"] > div:focus-within,
  div[data-baseweb="input"] > div:focus-within {{
    border-color: {ORANGE} !important;
    box-shadow: 0 0 0 1px {ORANGE} !important;
  }}
  input {{
    color: #FFFFFF !important;
  }}

  /* Segmented Role Switch */
  div[data-testid="stRadio"] > div {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    padding: 4px;
    border-radius: 8px;
    display: inline-flex;
    gap: 4px;
    margin-bottom: 10px;
  }}
  div[data-testid="stRadio"] label p {{
    color: #F5F5F5 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
  }}

  /* Expander & Footer */
  div[data-testid="stExpander"] {{
    background: {SURFACE} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    margin-top: 8px;
  }}
  div[data-testid="stExpander"] summary p {{
    color: #E5E7EB !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
  }}
  .lw-footer {{
    margin-top: 22px;
    padding-top: 12px;
    border-top: 1px solid {BORDER};
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 0.72rem;
    color: {DIM};
  }}
  .lw-footer b {{ color: {ORANGE}; }}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Load Model Artifact
# ------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error("Model artifact not found. Run `python run_final_pipeline.py` first.")
    st.stop()

art = load_artifact()
logo_b64 = img_to_b64(ICON_PATH)
logo_img = f'<img class="lw-logo" src="data:image/png;base64,{logo_b64}" alt="LOADWAY">' if logo_b64 else ""

# ------------------------------------------------------------------
# Session State
# ------------------------------------------------------------------
defaults = {
    "vehicle": "6-Wheeler Truck",
    "offer_fare": None,
    "last_sig": None,
    "offers": [],
    "request_posted": False,
    "accepted_offer": None,
    "bid_round": 1,
    "counter_target": None,
    "drv_bid": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------------------------------------------------------
# Top Brand Header
# ------------------------------------------------------------------
st.markdown(f"""
<div class="lw-header">
  <div class="lw-brand">
    {logo_img}
    <div>
      <div class="lw-wordmark">LOADWAY</div>
      <div class="lw-subtitle">Freight Marketplace &amp; Fair-Fare Dispatch</div>
    </div>
  </div>
  <div class="lw-header-right">
    <div class="lw-stat">
      <div class="lw-stat-label">Pricing Model</div>
      <div class="lw-stat-val">{art['model_name']}</div>
    </div>
    <div class="lw-vdiv"></div>
    <div class="lw-stat">
      <div class="lw-stat-label">Test MAPE</div>
      <div class="lw-stat-val accent">{art['test_mape_pct']:.2f}%</div>
    </div>
    <div class="lw-vdiv"></div>
    <div class="lw-stat">
      <div class="lw-stat-label">Status</div>
      <div class="lw-stat-val">Active</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

role = st.radio(
    "Workspace mode",
    ["Shipper Console", "Driver Console"],
    horizontal=True,
    label_visibility="collapsed",
)
is_driver = (role == "Driver Console")

# ------------------------------------------------------------------
# Two-Column Professional Dashboard Layout
# ------------------------------------------------------------------
left_col, right_col = st.columns([1.08, 1.0], gap="large")

with left_col:
    if not is_driver:
        st.markdown('<div class="lw-kicker">Step 01</div><div class="lw-sec-title">Select Vehicle Class</div>', unsafe_allow_html=True)
        vrow1 = st.columns(3, gap="small")
        vrow2 = st.columns(3, gap="small")
        for col, vname in zip(vrow1 + vrow2, art["known_vehicles"]):
            meta = VEHICLE_META[vname]
            is_sel = (st.session_state.vehicle == vname)
            with col:
                if st.button(
                    f"{meta['short']}  |  {meta['cap'].replace(' max', '')}",
                    key=f"veh_{vname}",
                    type="primary" if is_sel else "secondary",
                    width="stretch",
                ):
                    st.session_state.vehicle = vname
                    st.session_state.accepted_offer = None
                    st.rerun()

        st.write("")
        st.markdown('<div class="lw-kicker">Step 02</div><div class="lw-sec-title">Shipment &amp; Route Specification</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="small")
        with c1:
            pickup = st.selectbox("Pickup City", CITIES, index=0, key="pickup_city")
        with c2:
            drop_idx = 1 if pickup != "Islamabad" else 0
            dropoff = st.selectbox("Drop-off City", CITIES, index=drop_idx, key="dropoff_city")

        c3, c4 = st.columns(2, gap="small")
        with c3:
            distance = st.number_input("Distance (km)", min_value=1.0, max_value=3000.0, value=300.0, step=10.0, key="dist_km")
        with c4:
            bdate = st.date_input("Dispatch Date", value=pd.Timestamp("2025-11-15").date(), key="b_date")

        c5, c6 = st.columns(2, gap="small")
        with c5:
            default_wt = VEHICLE_META[st.session_state.vehicle]["default_wt"]
            unknown_wt = st.checkbox("Weight unknown (auto-impute median)", value=False, key="unk_wt")
            weight = st.number_input(
                f"Load Weight (kg) — {VEHICLE_META[st.session_state.vehicle]['cap']}",
                min_value=50.0, max_value=60000.0, value=float(default_wt),
                step=100.0, disabled=unknown_wt, key="wt_kg",
            )
        with c6:
            cargo = st.selectbox("Cargo Category (reference only)", CARGO_TYPES, index=0, key="cargo_type")
    else:
        pickup = st.session_state.get("pickup_city", "Lahore")
        dropoff = st.session_state.get("dropoff_city", "Islamabad")
        distance = float(st.session_state.get("dist_km", 300.0))
        unknown_wt = bool(st.session_state.get("unk_wt", False))
        weight = float(st.session_state.get("wt_kg", VEHICLE_META[st.session_state.vehicle]["default_wt"]))
        cargo = st.session_state.get("cargo_type", "General Goods")
        bdate = st.session_state.get("b_date", pd.Timestamp("2025-11-15").date())

    vehicle = st.session_state.vehicle
    wt_val = np.nan if unknown_wt else float(weight)

    # Live model inference
    row_df = pd.DataFrame([{
        "trip_id": "LIVE01", "date": pd.to_datetime(bdate),
        "origin": pickup, "destination": dropoff,
        "vehicle_type": vehicle, "cargo_type": cargo,
        "distance_km": float(distance), "weight_kg": wt_val,
    }])
    warns = EX.validate_booking_input(float(distance), wt_val, vehicle, art["known_vehicles"])
    exp = EX.explain_single_booking(art["model"], row_df)
    fair_fare = round_pkr(exp["predicted_fare_pkr"], 50)
    band_low = round_pkr(fair_fare * 0.85, 50)
    band_high = round_pkr(fair_fare * 1.15, 50)

    sig = (vehicle, float(distance), None if unknown_wt else float(weight), str(bdate))
    if st.session_state.offer_fare is None or st.session_state.last_sig != sig:
        st.session_state.offer_fare = fair_fare
        st.session_state.drv_bid = fair_fare
        st.session_state.last_sig = sig

    if is_driver:
        cust_offer = int(st.session_state.offer_fare)
        d_lbl, d_col, d_bg, d_bd, d_msg, d_diff = fare_status(cust_offer, fair_fare)
        wt_label = "Unknown (imputed)" if unknown_wt else f"{weight:,.0f} kg"

        st.markdown('<div class="lw-kicker">Incoming Dispatch Request</div><div class="lw-sec-title">Active Shipment Available</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="lw-panel" style="border-left:3px solid {ORANGE}">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap">
            <div>
              <div class="lw-city-lbl">Route</div>
              <div style="font-size:1.18rem;font-weight:800;color:#FFFFFF;margin-top:2px">{pickup} to {dropoff}</div>
              <div style="font-size:0.80rem;color:{MUTED};margin-top:6px">
                {distance:,.0f} km &nbsp;|&nbsp; {vehicle} &nbsp;|&nbsp; {wt_label} &nbsp;|&nbsp; {cargo}
              </div>
            </div>
            <div style="text-align:right">
              <div class="lw-city-lbl">Shipper Offer</div>
              <div style="font-size:1.65rem;font-weight:800;color:#FFFFFF;font-variant-numeric:tabular-nums">PKR {cust_offer:,.0f}</div>
              <span class="lw-tag" style="background:{d_bg};color:{d_col};border:1px solid {d_bd}">{d_lbl} ({d_diff:+.1f}%)</span>
            </div>
          </div>
          <div style="font-size:0.78rem;color:{MUTED};margin-top:12px;padding-top:10px;border-top:1px solid {BORDER}">
            {d_msg}. AI fair reference for this load is <b style="color:#FFFFFF">PKR {fair_fare:,.0f}</b> (range PKR {band_low:,.0f} – {band_high:,.0f}).
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="lw-kicker">Submit Bid</div><div class="lw-sec-title">Counter-Fare Controls</div>', unsafe_allow_html=True)
        dname = st.text_input("Driver / Carrier Name", value="Carrier Partner (Live Demo)")
        dq = st.columns(4, gap="small")
        for col_b, (bl, bv) in zip(dq, [
            ("Match Offer", cust_offer),
            ("Fair Fare", fair_fare),
            ("+5%", round_pkr(fair_fare * 1.05, 100)),
            ("+10%", round_pkr(fair_fare * 1.10, 100)),
        ]):
            with col_b:
                if st.button(f"{bl}\n{bv:,.0f}", key=f"dq_{bl}", width="stretch"):
                    st.session_state.drv_bid = int(bv)
                    st.rerun()

        if st.session_state.drv_bid is None:
            st.session_state.drv_bid = int(fair_fare)
        dc1, dc2 = st.columns([1.3, 1.0], gap="small")
        with dc1:
            custom_bid = st.number_input("Your Bid (PKR)", min_value=500, max_value=1000000, value=int(st.session_state.drv_bid), step=100)
            st.session_state.drv_bid = int(custom_bid)
        with dc2:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            if st.button("Send Bid to Shipper", type="primary", width="stretch"):
                new_offer = {
                    "id": f"LIVE-{random.randint(100,999)}",
                    "name": dname.strip() or "Carrier Partner",
                    "rating": "4.9",
                    "trips": 124,
                    "eta": 7,
                    "plate": "LHR-2026",
                    "note": "Live counter-offer submitted from Driver Console",
                    "fare": int(st.session_state.drv_bid),
                    "status": "pending",
                    "source": "driver_mode",
                }
                st.session_state.offers = [new_offer] + [o for o in st.session_state.offers if o.get("source") != "driver_mode"]
                st.session_state.request_posted = True
                st.success(f"Bid of PKR {new_offer['fare']:,.0f} submitted. Switch to Shipper Console to review and accept.")

# ------------------------------------------------------------------
# Right Column: Route Strip + Fair Fare Anchor + Offers / Explanation
# ------------------------------------------------------------------
with right_col:
    for w in warns:
        st.warning(f"Validation Alert: {w}")

    wt_label = "Imputed median" if unknown_wt else f"{weight:,.0f} kg"
    st.markdown(f"""
    <div class="lw-route">
      <div>
        <div class="lw-city-lbl">Origin</div>
        <div class="lw-city-val">{pickup}</div>
      </div>
      <div class="lw-route-arrow"></div>
      <div>
        <div class="lw-city-lbl">Destination</div>
        <div class="lw-city-val">{dropoff}</div>
      </div>
      <div class="lw-metric-chip">
        <div class="lw-city-lbl">Distance</div>
        <div class="lw-city-val" style="color:{ORANGE};font-variant-numeric:tabular-nums">{distance:,.0f} km</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    current_offer = int(st.session_state.offer_fare)
    s_lbl, s_col, s_bg, s_bd, s_msg, diff_pct = fare_status(current_offer, fair_fare)
    pin_pct = max(4.0, min(96.0, 50.0 + (diff_pct / 30.0) * 46.0))

    st.markdown(f"""
    <div class="lw-estimate">
      <div class="lw-est-grid">
        <div>
          <div class="lw-kicker" style="margin-bottom:4px">AI Fair-Fare Estimate</div>
          <div class="lw-est-price"><span class="lw-est-cur">PKR</span>{fair_fare:,.0f}</div>
          <div class="lw-est-sub">
            15% market band: <b>PKR {band_low:,.0f} – {band_high:,.0f}</b><br>
            {vehicle} &nbsp;/&nbsp; {wt_label}
          </div>
        </div>
        <div style="text-align:right">
          <span class="lw-tag" style="background:{s_bg};color:{s_col};border:1px solid {s_bd}">{s_lbl} ({diff_pct:+.1f}%)</span>
          <div style="font-size:0.74rem;color:{MUTED};margin-top:8px;max-width:190px">{s_msg}</div>
        </div>
      </div>
      <div class="lw-gauge">
        <div class="lw-gauge-track">
          <div class="lw-gauge-band"></div>
          <div class="lw-gauge-center"></div>
          <div class="lw-gauge-marker" style="left:{pin_pct:.1f}%"></div>
        </div>
        <div class="lw-gauge-axis">
          <span>-30%</span>
          <span>-15% ({band_low:,.0f})</span>
          <span style="color:#FFFFFF;font-weight:700">Fair</span>
          <span>+15% ({band_high:,.0f})</span>
          <span>+30%</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if not is_driver:
        if st.session_state.accepted_offer is not None:
            ao = st.session_state.accepted_offer
            ref_code = f"LW-{(ao['fare'] % 8999) + 1000}"
            st.markdown(f"""
            <div class="lw-receipt">
              <div class="lw-kicker" style="margin-bottom:6px">Dispatch Confirmed</div>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
                <div>
                  <div style="font-size:1.85rem;font-weight:800;color:#FFFFFF;font-variant-numeric:tabular-nums">PKR {ao['fare']:,.0f}</div>
                  <div style="font-size:0.86rem;color:#E5E7EB;margin-top:4px"><b>{ao['name']}</b> &nbsp;|&nbsp; Rating {ao['rating']} &nbsp;|&nbsp; {ao['plate']}</div>
                  <div style="font-size:0.78rem;color:{MUTED};margin-top:2px">{pickup} to {dropoff} ({distance:,.0f} km) &nbsp;|&nbsp; ETA {ao['eta']} min</div>
                </div>
                <div style="text-align:right">
                  <div class="lw-city-lbl" style="margin-bottom:5px">Dispatch Ref</div>
                  <div class="lw-ref">{ref_code}</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("New Booking", type="primary", width="stretch"):
                st.session_state.accepted_offer = None
                st.session_state.request_posted = False
                st.session_state.offers = []
                st.rerun()
        else:
            st.markdown('<div class="lw-kicker">Step 03</div><div class="lw-sec-title">Propose Your Fare</div>', unsafe_allow_html=True)
            qcols = st.columns(5, gap="small")
            for col_q, (ql, qv) in zip(qcols, [
                ("-10%", round_pkr(fair_fare * 0.90, 100)),
                ("-5%",  round_pkr(fair_fare * 0.95, 100)),
                ("Fair", fair_fare),
                ("+5%",  round_pkr(fair_fare * 1.05, 100)),
                ("+10%", round_pkr(fair_fare * 1.10, 100)),
            ]):
                with col_q:
                    if st.button(f"{ql}\n{qv:,.0f}", key=f"q_{ql}", width="stretch"):
                        st.session_state.offer_fare = int(qv)
                        st.rerun()

            oc1, oc2 = st.columns([1.25, 1.0], gap="small")
            with oc1:
                typed_offer = st.number_input(
                    "Offer Fare (PKR)", min_value=500, max_value=1000000,
                    value=int(st.session_state.offer_fare), step=100,
                )
                st.session_state.offer_fare = int(typed_offer)
            with oc2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                if st.button("Request Driver Bids", type="primary", width="stretch"):
                    st.session_state.bid_round += 1
                    sim_offers = generate_driver_offers(
                        int(st.session_state.offer_fare), fair_fare, seed_val=42 + st.session_state.bid_round
                    )
                    live_bids = [o for o in st.session_state.offers if o.get("source") == "driver_mode"]
                    st.session_state.offers = live_bids + sim_offers
                    st.session_state.request_posted = True
                    st.session_state.counter_target = None
                    st.rerun()

    # Exact model factor breakdown
    with st.expander("Fare Calculation Breakdown (Model Explainability)"):
        st.caption(
            f"Model: {art['model_name']} | Baseline typical booking: PKR {exp['base_typical_fare_pkr']:,.0f} | "
            "Exact multiplicative log-linear contributions."
        )
        bdf = pd.DataFrame(exp["breakdown"])[["factor", "multiplier", "pct_vs_typical"]]
        bdf.columns = ["Factor", "Multiplier", "Effect vs Typical (%)"]
        st.dataframe(bdf, width="stretch", hide_index=True)

# ------------------------------------------------------------------
# Full-Width Driver Bids Feed (Shipper Mode)
# ------------------------------------------------------------------
if not is_driver and st.session_state.accepted_offer is None and st.session_state.request_posted and st.session_state.offers:
    active_offers = [o for o in st.session_state.offers if o["status"] != "declined"]
    st.write("")
    st.markdown(
        f'<div class="lw-kicker">Step 04 — Demo Bids</div>'
        f'<div class="lw-sec-title">Incoming Carrier Offers ({len(active_offers)} active)</div>',
        unsafe_allow_html=True,
    )
    if not active_offers:
        st.info("All offers declined. Adjust your offer and click Request Driver Bids again.")
    for offer in active_offers:
        _, dcol, dbg, dbd, _, ddiff = fare_status(offer["fare"], fair_fare)
        initials = "".join(p[0] for p in offer["name"].split()[:2]).upper()
        is_live = (offer.get("source") == "driver_mode")
        live_cls = "live" if is_live else ""
        live_badge = f' &nbsp;<span class="lw-tag" style="background:rgba(252,139,0,0.18);color:{ORANGE};border:1px solid {ORANGE};padding:2px 7px;font-size:0.60rem">LIVE BID</span>' if is_live else ""
        st.markdown(f"""
        <div class="lw-bid {live_cls}">
          <div class="lw-bid-row">
            <div class="lw-bid-left">
              <div class="lw-initials">{initials}</div>
              <div>
                <div class="lw-drv-name">{offer['name']}{live_badge}</div>
                <div class="lw-drv-sub">Rating {offer['rating']} &nbsp;|&nbsp; {offer['trips']} trips &nbsp;|&nbsp; {offer['plate']} &nbsp;|&nbsp; {offer['note']}</div>
              </div>
            </div>
            <div class="lw-bid-right">
              <div class="lw-bid-price">PKR {offer['fare']:,.0f}</div>
              <div class="lw-bid-eta">ETA {offer['eta']} min &nbsp;|&nbsp; <span class="lw-tag" style="background:{dbg};color:{dcol};border:1px solid {dbd};padding:1px 6px;font-size:0.62rem">{ddiff:+.1f}% vs Fair</span></div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        b1, b2, b3, _spacer = st.columns([1.2, 0.9, 0.85, 1.5], gap="small")
        with b1:
            if st.button(f"Accept PKR {offer['fare']:,.0f}", key=f"acc_{offer['id']}", type="primary", width="stretch"):
                st.session_state.accepted_offer = offer
                st.rerun()
        with b2:
            if st.button("Counter", key=f"cnt_btn_{offer['id']}", width="stretch"):
                st.session_state.counter_target = offer["id"]
                st.rerun()
        with b3:
            if st.button("Decline", key=f"dec_{offer['id']}", width="stretch"):
                offer["status"] = "declined"
                st.rerun()

        if st.session_state.counter_target == offer["id"]:
            mid_bid = round_pkr((offer["fare"] + int(st.session_state.offer_fare)) / 2, 100)
            cc1, cc2, _sp = st.columns([1.3, 0.9, 2.0], gap="small")
            with cc1:
                new_bid = st.number_input("Counter Fare (PKR)", min_value=500, max_value=1000000, value=int(mid_bid), step=100, key=f"cnt_val_{offer['id']}")
            with cc2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                if st.button("Submit Counter", key=f"cnt_send_{offer['id']}", type="primary", width="stretch"):
                    if new_bid >= fair_fare * 0.92:
                        offer["fare"] = int(new_bid)
                        offer["note"] = "Counter-offer accepted by carrier"
                    else:
                        offer["fare"] = round_pkr((new_bid + offer["fare"]) / 2, 100)
                        offer["note"] = "Carrier countered at midpoint"
                    st.session_state.counter_target = None
                    st.rerun()

# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
st.markdown(
    '<div class="lw-footer">'
    '<div><b>LOADWAY</b> &nbsp;|&nbsp; NUTECH Department of Software Engineering &nbsp;|&nbsp; Data Science Final CCP (Nihal Raza, F23608053)</div>'
    '<div>Predictions powered by Ridge+ W3 (synthetic dataset, seed 42). Carrier bids are simulated for demonstration.</div>'
    '</div>',
    unsafe_allow_html=True,
)

"""LOADWAY — inDrive-Style Freight Marketplace & Fair-Fare Bidding App.

Uses the exact uploaded LOADWAY orange (#FC8B00) & black (#0D0D0D) branding
and powers live fair-fare anchoring, ±15% fairness bands, factor breakdowns,
and input guardrails from the trained Ridge+ W3 model artifact.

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
ORANGE_DARK = "#D97500"
ORANGE_SOFT = "#FFF3E0"
BLACK = "#0E0E0E"
CHARCOAL = "#1A1A1A"
GREEN = "#16A34A"
GREEN_BG = "#DCFCE7"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
RED = "#DC2626"
RED_BG = "#FEE2E2"

CITIES = [
    "Lahore", "Islamabad", "Rawalpindi", "Karachi", "Faisalabad",
    "Multan", "Peshawar", "Quetta", "Sialkot", "Hyderabad",
]

CARGO_TYPES = [
    "General Goods", "Food & Grocery", "Construction Material",
    "Machinery", "Textile", "Furniture", "Agricultural Produce", "Electronics",
]

VEHICLE_META = {
    "Suzuki Pickup":     {"cap": "Up to 1,000 kg",  "short": "Pickup",     "icon": "🛻", "default_wt": 700},
    "Shehzore":          {"cap": "Up to 3,000 kg",  "short": "Shehzore",   "icon": "🚐", "default_wt": 1800},
    "Mazda":             {"cap": "Up to 5,000 kg",  "short": "Mazda",      "icon": "🚚", "default_wt": 3200},
    "6-Wheeler Truck":   {"cap": "Up to 10,000 kg", "short": "6-Wheeler",  "icon": "🚛", "default_wt": 6000},
    "10-Wheeler Truck":  {"cap": "Up to 20,000 kg", "short": "10-Wheeler", "icon": "🚛", "default_wt": 12000},
    "Trailer":           {"cap": "Up to 30,000 kg", "short": "Trailer",    "icon": "🚜", "default_wt": 20000},
}

DRIVER_POOL = [
    {"name": "Muhammad Usman",  "rating": 4.9, "trips": 312, "eta": 8,  "plate": "LEA-4821", "truck_note": "Clean flatbed · Rope & tarp"},
    {"name": "Tariq Mahmood",   "rating": 4.8, "trips": 247, "eta": 11, "plate": "ISB-9104", "truck_note": "Covered body · GPS tracked"},
    {"name": "Imran Qureshi",   "rating": 4.7, "trips": 189, "eta": 14, "plate": "RWP-3357", "truck_note": "Heavy straps · Experienced crew"},
    {"name": "Bilal Ahmed",     "rating": 4.9, "trips": 428, "eta": 6,  "plate": "FSD-7742", "truck_note": "Fast highway run · Insured"},
]

st.set_page_config(
    page_title="LOADWAY — Offer Your Freight Fare",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🚚",
    layout="centered",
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
        return "Very Low", RED, RED_BG, "Drivers likely to counter higher", diff_pct
    if diff_pct < -5.0:
        return "Below Fair", AMBER, AMBER_BG, "Slightly below AI estimate — may wait longer", diff_pct
    if diff_pct <= 15.0:
        return "Fair Offer", GREEN, GREEN_BG, "Inside ±15% fairness zone — fast acceptance", diff_pct
    return "Generous", GREEN, GREEN_BG, "Above AI fair fare — instant driver matches", diff_pct


def generate_driver_offers(customer_offer: int, fair_fare: int, seed_val: int):
    rng = random.Random(seed_val)
    # Mix of exact match, slight counter, and competitive undercut (classic inDrive feed)
    targets = [
        round_pkr(customer_offer),                                        # accepts customer's bid
        round_pkr(max(customer_offer, fair_fare * rng.uniform(0.98, 1.03))),
        round_pkr(max(customer_offer * 1.04, fair_fare * rng.uniform(1.04, 1.09))),
        round_pkr(max(customer_offer * 1.08, fair_fare * rng.uniform(1.10, 1.16))),
    ]
    # Ensure variety when customer already bids high
    if customer_offer > fair_fare * 1.12:
        targets = [
            round_pkr(fair_fare * 0.99),
            round_pkr(customer_offer),
            round_pkr(fair_fare * 1.04),
            round_pkr(customer_offer * 1.03),
        ]
    offers = []
    for i, (drv, bid) in enumerate(zip(DRIVER_POOL, targets)):
        offers.append({
            "id": f"DRV-{i+1}",
            "name": drv["name"],
            "rating": drv["rating"],
            "trips": drv["trips"],
            "eta": drv["eta"],
            "plate": drv["plate"],
            "truck_note": drv["truck_note"],
            "fare": int(bid),
            "status": "pending",   # pending | accepted | declined
            "source": "sim",
        })
    return offers


# ------------------------------------------------------------------
# Custom inDrive-inspired LOADWAY DARK Theme (#0A0A0A Black + #FC8B00 Orange)
# ------------------------------------------------------------------
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

  html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F5F5F5;
  }}
  .stApp {{
    background: radial-gradient(circle at 50% -10%, rgba(252,139,0,0.16) 0%, #0A0A0A 42%, #050505 100%);
  }}
  .block-container {{
    max-width: 780px;
    padding-top: 1.0rem;
    padding-bottom: 2.5rem;
  }}
  h1, h2, h3, h4, h5, h6 {{
    color: #FFFFFF !important;
  }}
  label, .stCheckbox label p, div[data-testid="stWidgetLabel"] p {{
    color: #E5E7EB !important;
    font-weight: 600 !important;
  }}
  /* Top Brand Bar */
  .lw-topbar {{
    background: linear-gradient(135deg, {ORANGE} 0%, #FF9F1C 100%);
    border-radius: 18px;
    padding: 14px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 10px 30px rgba(252, 139, 0, 0.35);
    margin-bottom: 14px;
    border: 1px solid #FFB347;
  }}
  .lw-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .lw-logo-img {{
    width: 52px;
    height: 52px;
    border-radius: 12px;
    border: 2.5px solid {BLACK};
    box-shadow: 0 4px 12px rgba(0,0,0,0.30);
  }}
  .lw-wordmark {{
    font-size: 1.60rem;
    font-weight: 900;
    color: #080808;
    letter-spacing: -0.6px;
    line-height: 1.05;
  }}
  .lw-tagline {{
    font-size: 0.78rem;
    font-weight: 700;
    color: #1F1200;
    margin-top: 2px;
  }}
  .lw-badge {{
    background: #0A0A0A;
    color: {ORANGE};
    font-size: 0.72rem;
    font-weight: 800;
    padding: 7px 12px;
    border-radius: 999px;
    letter-spacing: 0.2px;
    white-space: nowrap;
    border: 1px solid #2A2A2A;
  }}

  /* Dark Cards */
  .lw-card {{
    background: #141414;
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
    border: 1px solid #2A2A2A;
    margin-bottom: 12px;
    color: #F5F5F5;
  }}
  .lw-route {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 12px 16px;
    background: #141414;
    border-radius: 14px;
    border: 1px solid #2B2B2B;
    margin-bottom: 10px;
  }}
  .lw-dots {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 3px;
  }}
  .lw-dot-o {{ width: 12px; height: 12px; border-radius: 50%; background: {ORANGE}; border: 2px solid #FFFFFF; }}
  .lw-dot-line {{ width: 2px; height: 22px; background: repeating-linear-gradient(to bottom, {ORANGE} 0 4px, transparent 4px 7px); }}
  .lw-dot-b {{ width: 12px; height: 12px; border-radius: 3px; background: #FFFFFF; border: 2px solid {ORANGE}; }}
  .lw-route-cities {{ flex: 1; display: flex; flex-direction: column; gap: 10px; }}
  .lw-city-row {{ display: flex; justify-content: space-between; align-items: center; }}
  .lw-city-lbl {{ font-size: 0.67rem; color: {ORANGE}; text-transform: uppercase; font-weight: 800; letter-spacing: 0.5px; }}
  .lw-city-name {{ font-size: 0.98rem; font-weight: 800; color: #FFFFFF; }}
  .lw-dist-pill {{
    background: {ORANGE};
    color: #080808;
    font-size: 0.80rem;
    font-weight: 900;
    padding: 7px 13px;
    border-radius: 999px;
    white-space: nowrap;
  }}

  /* AI Fair Fare Hero Box */
  .lw-fair-box {{
    background: linear-gradient(145deg, #161616 0%, #0D0D0D 100%);
    color: #FFFFFF;
    border-radius: 16px;
    padding: 18px 20px;
    margin: 8px 0 14px 0;
    border: 1.5px solid {ORANGE};
    box-shadow: 0 8px 28px rgba(252, 139, 0, 0.14);
  }}
  .lw-fair-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .lw-fair-title {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.7px; color: {ORANGE}; font-weight: 800; }}
  .lw-fair-price {{ font-size: 2.15rem; font-weight: 900; color: #FFFFFF; line-height: 1.1; }}
  .lw-fair-sub {{ font-size: 0.80rem; color: #D1D5DB; margin-top: 2px; }}
  .lw-pill {{
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.2px;
  }}

  /* Fairness Bar Gauge */
  .lw-gauge-wrap {{ margin-top: 14px; }}
  .lw-gauge-track {{
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, #EF4444 0%, #F59E0B 24%, #22C55E 32%, #22C55E 68%, {ORANGE} 100%);
  }}
  .lw-gauge-pin {{
    position: absolute;
    top: -5px;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: {ORANGE};
    border: 3px solid #0A0A0A;
    box-shadow: 0 0 0 2px #FFFFFF, 0 2px 8px rgba(0,0,0,0.65);
    transform: translateX(-50%);
  }}
  .lw-gauge-labels {{
    display: flex;
    justify-content: space-between;
    font-size: 0.69rem;
    color: #A3A3A3;
    margin-top: 6px;
  }}

  /* Driver Bid Cards */
  .lw-driver-card {{
    background: #141414;
    border-radius: 16px;
    padding: 15px 17px;
    border: 1.5px solid #2A2A2A;
    box-shadow: 0 4px 16px rgba(0,0,0,0.45);
    margin-bottom: 6px;
  }}
  .lw-driver-card.custom {{
    border-color: {ORANGE};
    background: #1C1306;
    box-shadow: 0 4px 18px rgba(252,139,0,0.22);
  }}
  .lw-drv-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }}
  .lw-avatar {{
    width: 46px; height: 46px; border-radius: 50%;
    background: #1F1406; color: {ORANGE};
    border: 2px solid {ORANGE};
    display: flex; align-items: center; justify-content: center;
    font-weight: 900; font-size: 1rem; flex-shrink: 0;
  }}
  .lw-drv-info {{ flex: 1; }}
  .lw-drv-name {{ font-weight: 800; font-size: 0.99rem; color: #FFFFFF; }}
  .lw-drv-meta {{ font-size: 0.76rem; color: #A3A3A3; margin-top: 2px; }}
  .lw-drv-fare {{ text-align: right; }}
  .lw-drv-price {{ font-size: 1.42rem; font-weight: 900; color: {ORANGE}; line-height: 1.05; }}
  .lw-drv-eta {{ font-size: 0.74rem; color: #D4D4D4; font-weight: 600; margin-top: 3px; }}

  /* Confirmed Ride Receipt */
  .lw-confirmed {{
    background: linear-gradient(135deg, #1A1205 0%, #0D0D0D 100%);
    color: #FFFFFF;
    border-radius: 18px;
    padding: 20px 22px;
    border: 2px solid {ORANGE};
    box-shadow: 0 10px 32px rgba(252,139,0,0.24);
    margin-bottom: 12px;
  }}
  .lw-code {{
    display: inline-block;
    background: {ORANGE};
    color: #080808;
    font-weight: 900;
    font-size: 1.05rem;
    padding: 5px 15px;
    border-radius: 9px;
    letter-spacing: 1px;
  }}

  /* Buttons */
  div.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {ORANGE} 0%, #FF9F1C 100%) !important;
    color: #080808 !important;
    border: 1.5px solid #FFB347 !important;
    border-radius: 12px !important;
    font-weight: 800 !important;
    padding: 0.55rem 1rem !important;
    box-shadow: 0 4px 14px rgba(252,139,0,0.25);
  }}
  div.stButton > button[kind="primary"]:hover {{
    background: #FFA726 !important;
    color: #000000 !important;
    border-color: #FFFFFF !important;
  }}
  div.stButton > button[kind="secondary"] {{
    background-color: #171717 !important;
    color: #F5F5F5 !important;
    border: 1.2px solid #303030 !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
  }}
  div.stButton > button[kind="secondary"]:hover {{
    border-color: {ORANGE} !important;
    background-color: #241706 !important;
    color: {ORANGE} !important;
  }}

  /* Inputs & Selectboxes */
  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div {{
    background-color: #161616 !important;
    border-color: #303030 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
  }}
  div[data-baseweb="select"] > div:focus-within,
  div[data-baseweb="input"] > div:focus-within {{
    border-color: {ORANGE} !important;
    box-shadow: 0 0 0 1px {ORANGE} !important;
  }}
  input {{
    color: #FFFFFF !important;
  }}

  /* Mode Switch Tabs */
  div[data-testid="stRadio"] > div {{
    background: #161616;
    border: 1px solid #2C2C2C;
    padding: 5px;
    border-radius: 999px;
    display: inline-flex;
    gap: 6px;
  }}
  div[data-testid="stRadio"] label p {{
    color: #F5F5F5 !important;
    font-weight: 700 !important;
  }}

  /* Expander */
  div[data-testid="stExpander"] {{
    background: #121212 !important;
    border: 1px solid #2C2C2C !important;
    border-radius: 14px !important;
  }}
  div[data-testid="stExpander"] summary p {{
    color: {ORANGE} !important;
    font-weight: 800 !important;
  }}

  .lw-footer {{
    text-align: center;
    font-size: 0.72rem;
    color: #888888;
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px solid #262626;
  }}
  .lw-footer b {{ color: {ORANGE}; }}
  #MainMenu, footer {{ visibility: hidden; }}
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
logo_tag = f'<img class="lw-logo-img" src="data:image/png;base64,{logo_b64}" alt="LOADWAY">' if logo_b64 else ""

# ------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------
if "vehicle" not in st.session_state:
    st.session_state.vehicle = "6-Wheeler Truck"
if "offer_fare" not in st.session_state:
    st.session_state.offer_fare = None
if "last_sig" not in st.session_state:
    st.session_state.last_sig = None
if "offers" not in st.session_state:
    st.session_state.offers = []
if "request_posted" not in st.session_state:
    st.session_state.request_posted = False
if "accepted_offer" not in st.session_state:
    st.session_state.accepted_offer = None
if "bid_round" not in st.session_state:
    st.session_state.bid_round = 1
if "counter_target" not in st.session_state:
    st.session_state.counter_target = None

# ------------------------------------------------------------------
# Top Branded LOADWAY Header
# ------------------------------------------------------------------
st.markdown(f"""
<div class="lw-topbar">
  <div class="lw-brand">
    {logo_tag}
    <div>
      <div class="lw-wordmark">LOADWAY</div>
      <div class="lw-tagline">Name your fare · Freight bidding powered by AI</div>
    </div>
  </div>
  <div class="lw-badge">⚡ {art['model_name']} · {art['test_mape_pct']:.2f}% MAPE</div>
</div>
""", unsafe_allow_html=True)

# Mode switcher (Customer vs Driver — classic inDrive two-sided experience)
mode = st.radio(
    "Switch view",
    ["📦  Shipper — Offer Fare & Pick Driver", "🚛  Driver — View Request & Send Fare"],
    horizontal=True,
    label_visibility="collapsed",
)
is_driver_mode = mode.startswith("🚛")

# ------------------------------------------------------------------
# Shared Booking Form (Collapsible when browsing offers)
# ------------------------------------------------------------------
if not is_driver_mode:
    st.markdown("##### 1. Select vehicle")
    vcols = st.columns(6, gap="small")
    for col, vname in zip(vcols, art["known_vehicles"]):
        meta = VEHICLE_META[vname]
        active = (st.session_state.vehicle == vname)
        with col:
            if st.button(
                f"{meta['icon']}\n{meta['short']}",
                key=f"veh_{vname}",
                type="primary" if active else "secondary",
                use_container_width=True,
            ):
                st.session_state.vehicle = vname
                st.session_state.accepted_offer = None
                st.rerun()

    st.markdown("##### 2. Route & cargo details")
    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    with c1:
        pickup = st.selectbox("Pickup city", CITIES, index=0, key="pickup_city")
    with c2:
        drop_idx = 1 if pickup != "Islamabad" else 0
        dropoff = st.selectbox("Drop-off city", CITIES, index=drop_idx, key="dropoff_city")
    with c3:
        distance = st.number_input("Distance (km)", min_value=1.0, max_value=3000.0, value=300.0, step=10.0, key="dist_km")

    c4, c5, c6 = st.columns([1.3, 1.2, 1.0])
    with c4:
        default_wt = VEHICLE_META[st.session_state.vehicle]["default_wt"]
        unknown_wt = st.checkbox("Weight unknown (auto-impute)", value=False, key="unk_wt")
        weight = st.number_input(
            f"Weight (kg) — {VEHICLE_META[st.session_state.vehicle]['cap']}",
            min_value=50.0, max_value=60000.0, value=float(default_wt),
            step=100.0, disabled=unknown_wt, key="wt_kg",
        )
    with c5:
        cargo = st.selectbox("Cargo type (info only)", CARGO_TYPES, index=0, key="cargo_type")
    with c6:
        bdate = st.date_input("Booking date", value=pd.Timestamp("2025-11-15").date(), key="b_date")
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

# Compute live AI fair fare & explanation from Ridge+ W3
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

# Sync default offer fare when route/vehicle/weight changes
sig = (vehicle, float(distance), None if unknown_wt else float(weight), str(bdate))
if st.session_state.offer_fare is None or st.session_state.last_sig != sig:
    st.session_state.offer_fare = fair_fare
    st.session_state.last_sig = sig

for w in warns:
    st.warning(f"⚠️ {w}")

# Route Summary Strip (always visible like inDrive)
wt_label = "Weight unknown (imputed)" if unknown_wt else f"{weight:,.0f} kg"
st.markdown(f"""
<div class="lw-route">
  <div class="lw-dots">
    <div class="lw-dot-o"></div>
    <div class="lw-dot-line"></div>
    <div class="lw-dot-b"></div>
  </div>
  <div class="lw-route-cities">
    <div class="lw-city-row">
      <div><div class="lw-city-lbl">Pickup</div><div class="lw-city-name">{pickup}</div></div>
      <div style="font-size:0.75rem;color:#D4D4D4;font-weight:600">{VEHICLE_META[vehicle]['icon']} {vehicle}</div>
    </div>
    <div class="lw-city-row">
      <div><div class="lw-city-lbl">Drop-off</div><div class="lw-city-name">{dropoff}</div></div>
      <div style="font-size:0.75rem;color:#A3A3A3;font-weight:600">{wt_label} · {cargo}</div>
    </div>
  </div>
  <div class="lw-dist-pill">{distance:,.0f} km</div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# AI Fair Fare Anchor + Fairness Gauge
# ------------------------------------------------------------------
current_offer = int(st.session_state.offer_fare)
s_lbl, s_col, s_bg, s_msg, diff_pct = fare_status(current_offer, fair_fare)
# Gauge maps -30% .. +30% onto 4% .. 96%
pin_pct = max(4.0, min(96.0, 50.0 + (diff_pct / 30.0) * 46.0))

st.markdown(f"""
<div class="lw-fair-box">
  <div class="lw-fair-top">
    <div>
      <div class="lw-fair-title">AI Recommended Fair Fare ({art['model_name']})</div>
      <div class="lw-fair-price">PKR {fair_fare:,.0f}</div>
      <div class="lw-fair-sub">±15% fairness band: <b>PKR {band_low:,.0f} – PKR {band_high:,.0f}</b></div>
    </div>
    <div style="text-align:right">
      <span class="lw-pill" style="background:{s_bg};color:{s_col}">{s_lbl} ({diff_pct:+.1f}%)</span>
      <div style="font-size:0.74rem;color:#D1D5DB;margin-top:6px">{s_msg}</div>
    </div>
  </div>
  <div class="lw-gauge-wrap">
    <div class="lw-gauge-track">
      <div class="lw-gauge-pin" style="left:{pin_pct:.1f}%"></div>
    </div>
    <div class="lw-gauge-labels">
      <span>−30% (Too low)</span>
      <span>−15% (PKR {band_low:,.0f})</span>
      <span style="color:#FC8B00;font-weight:700">AI Fair</span>
      <span>+15% (PKR {band_high:,.0f})</span>
      <span>+30%</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ==================================================================
# SHIPPER MODE — Offer Your Fare & Live Driver Counter-Offers
# ==================================================================
if not is_driver_mode:
    if st.session_state.accepted_offer is not None:
        ao = st.session_state.accepted_offer
        st.markdown(f"""
        <div class="lw-confirmed">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
            <div>
              <div style="font-size:0.75rem;color:{ORANGE};font-weight:800;letter-spacing:0.6px;text-transform:uppercase">✅ Load Confirmed — Driver On The Way</div>
              <div style="font-size:1.7rem;font-weight:900;margin:4px 0">PKR {ao['fare']:,.0f}</div>
              <div style="font-size:0.88rem;color:#E5E7EB"><b>{ao['name']}</b> · ★ {ao['rating']} · {ao['plate']} · ETA {ao['eta']} min</div>
              <div style="font-size:0.80rem;color:#9CA3AF;margin-top:4px">{pickup} → {dropoff} ({distance:,.0f} km) · {vehicle} · {wt_label}</div>
            </div>
            <div style="text-align:center">
              <div style="font-size:0.68rem;color:#9CA3AF;margin-bottom:4px">PICKUP CODE</div>
              <div class="lw-code">LW-{(ao['fare'] % 8999) + 1000}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🔄 Book Another Load", type="primary", use_container_width=True):
            st.session_state.accepted_offer = None
            st.session_state.request_posted = False
            st.session_state.offers = []
            st.rerun()
    else:
        st.markdown("##### 3. Offer your fare (inDrive style)")
        q1, q2, q3, q4, q5 = st.columns(5, gap="small")
        quick_opts = [
            ("−10%", round_pkr(fair_fare * 0.90, 100)),
            ("−5%",  round_pkr(fair_fare * 0.95, 100)),
            ("AI Fair", fair_fare),
            ("+5%",  round_pkr(fair_fare * 1.05, 100)),
            ("+10%", round_pkr(fair_fare * 1.10, 100)),
        ]
        for col, (lbl, val) in zip([q1, q2, q3, q4, q5], quick_opts):
            with col:
                if st.button(f"{lbl}\nPKR {val:,.0f}", key=f"q_{lbl}", use_container_width=True):
                    st.session_state.offer_fare = int(val)
                    st.rerun()

        oc1, oc2 = st.columns([1.4, 1.0])
        with oc1:
            typed_offer = st.number_input(
                "Your offered fare (PKR)",
                min_value=500, max_value=1000000,
                value=int(st.session_state.offer_fare),
                step=100,
            )
            st.session_state.offer_fare = int(typed_offer)
        with oc2:
            st.write("")
            st.write("")
            if st.button("🚀 Find Drivers — Send Offer", type="primary", use_container_width=True):
                st.session_state.bid_round += 1
                sim_offers = generate_driver_offers(
                    int(st.session_state.offer_fare), fair_fare, seed_val=42 + st.session_state.bid_round
                )
                # Preserve any live offers sent from Driver Mode!
                live_driver_bids = [o for o in st.session_state.offers if o.get("source") == "driver_mode"]
                st.session_state.offers = live_driver_bids + sim_offers
                st.session_state.request_posted = True
                st.session_state.counter_target = None
                st.rerun()

        # Live Driver Offers Feed
        if st.session_state.request_posted and st.session_state.offers:
            active_offers = [o for o in st.session_state.offers if o["status"] != "declined"]
            st.markdown(f"##### 4. Driver offers ({len(active_offers)} responding) · *Demo bids*")
            if not active_offers:
                st.info("You declined all offers. Raise your fare slightly or click **Find Drivers** again.")
            for offer in active_offers:
                _, dcol, dbg, _, ddiff = fare_status(offer["fare"], fair_fare)
                initials = "".join(p[0] for p in offer["name"].split()[:2])
                custom_cls = "custom" if offer.get("source") == "driver_mode" else ""
                live_tag = ' · <span style="color:#FC8B00;font-weight:800">LIVE FROM DRIVER MODE</span>' if offer.get("source") == "driver_mode" else ""
                st.markdown(f"""
                <div class="lw-driver-card {custom_cls}">
                  <div class="lw-drv-top">
                    <div class="lw-avatar">{initials}</div>
                    <div class="lw-drv-info">
                      <div class="lw-drv-name">{offer['name']}{live_tag}</div>
                      <div class="lw-drv-meta">★ {offer['rating']} ({offer['trips']} trips) · {offer['plate']} · {offer['truck_note']}</div>
                      <div style="margin-top:5px">
                        <span class="lw-pill" style="background:{dbg};color:{dcol}">{ddiff:+.1f}% vs AI Fair</span>
                      </div>
                    </div>
                    <div class="lw-drv-fare">
                      <div class="lw-drv-price">PKR {offer['fare']:,.0f}</div>
                      <div class="lw-drv-eta">🕒 {offer['eta']} min away</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                b1, b2, b3 = st.columns([1.4, 1.0, 0.9])
                with b1:
                    if st.button(f"✓ Accept PKR {offer['fare']:,.0f}", key=f"acc_{offer['id']}", type="primary", use_container_width=True):
                        st.session_state.accepted_offer = offer
                        st.rerun()
                with b2:
                    if st.button("⇄ Counter", key=f"cnt_btn_{offer['id']}", use_container_width=True):
                        st.session_state.counter_target = offer["id"]
                        st.rerun()
                with b3:
                    if st.button("✕ Decline", key=f"dec_{offer['id']}", use_container_width=True):
                        offer["status"] = "declined"
                        st.rerun()

                # Inline Counter-Offer Box
                if st.session_state.counter_target == offer["id"]:
                    mid_bid = round_pkr((offer["fare"] + int(st.session_state.offer_fare)) / 2, 100)
                    cc1, cc2 = st.columns([1.5, 1.0])
                    with cc1:
                        new_bid = st.number_input("Your counter-fare (PKR)", min_value=500, max_value=1000000, value=int(mid_bid), step=100, key=f"cnt_val_{offer['id']}")
                    with cc2:
                        st.write("")
                        if st.button("Send Counter", key=f"cnt_send_{offer['id']}", type="primary", use_container_width=True):
                            # Realistic response: driver accepts if counter >= 92% of AI fair fare, else meets halfway
                            if new_bid >= fair_fare * 0.92:
                                offer["fare"] = int(new_bid)
                                offer["truck_note"] = "Accepted your counter-offer!"
                            else:
                                offer["fare"] = round_pkr((new_bid + offer["fare"]) / 2, 100)
                                offer["truck_note"] = "Driver countered halfway"
                            st.session_state.counter_target = None
                            st.rerun()

# ==================================================================
# DRIVER MODE — Incoming Request & Send Counter-Fare (inDrive Driver)
# ==================================================================
else:
    cust_offer = int(st.session_state.offer_fare)
    lbl, col, bg, msg, ddiff = fare_status(cust_offer, fair_fare)
    st.markdown(f"""
    <div class="lw-card" style="border:2px solid {ORANGE}">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
        <div>
          <div style="font-size:0.72rem;font-weight:800;color:{ORANGE};text-transform:uppercase;letter-spacing:0.6px">🔔 New Load Request Nearby</div>
          <div style="font-size:1.15rem;font-weight:800;color:#FFFFFF;margin-top:2px">{pickup} → {dropoff} ({distance:,.0f} km)</div>
          <div style="font-size:0.82rem;color:#D4D4D4">{VEHICLE_META[vehicle]['icon']} {vehicle} · {wt_label} · {cargo}</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:0.7rem;color:{ORANGE};font-weight:800">CUSTOMER OFFER</div>
          <div style="font-size:1.75rem;font-weight:900;color:#FFFFFF">PKR {cust_offer:,.0f}</div>
          <span class="lw-pill" style="background:{bg};color:{col}">{lbl} ({ddiff:+.1f}% vs AI Fair)</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### Send your fare to customer")
    dname = st.text_input("Driver name", value="Your Truck (Driver Demo)")
    dq1, dq2, dq3, dq4 = st.columns(4, gap="small")
    drv_quick = [
        ("Accept Offer", cust_offer),
        ("AI Fair", fair_fare),
        ("+5%", round_pkr(fair_fare * 1.05, 100)),
        ("+10%", round_pkr(fair_fare * 1.10, 100)),
    ]
    if "drv_bid" not in st.session_state:
        st.session_state.drv_bid = int(fair_fare)
    for col_btn, (blbl, bval) in zip([dq1, dq2, dq3, dq4], drv_quick):
        with col_btn:
            if st.button(f"{blbl}\nPKR {bval:,.0f}", key=f"dq_{blbl}", use_container_width=True):
                st.session_state.drv_bid = int(bval)
                st.rerun()

    dc1, dc2 = st.columns([1.4, 1.0])
    with dc1:
        custom_bid = st.number_input("Your fare bid (PKR)", min_value=500, max_value=1000000, value=int(st.session_state.drv_bid), step=100)
        st.session_state.drv_bid = int(custom_bid)
    with dc2:
        st.write("")
        st.write("")
        if st.button("📨 Send Fare to Shipper", type="primary", use_container_width=True):
            live_id = f"LIVE-{random.randint(100,999)}"
            new_offer = {
                "id": live_id,
                "name": dname.strip() or "Driver Partner",
                "rating": 4.9,
                "trips": 124,
                "eta": 7,
                "plate": "LHR-2026",
                "truck_note": "Live bid sent from Driver Mode",
                "fare": int(st.session_state.drv_bid),
                "status": "pending",
                "source": "driver_mode",
            }
            st.session_state.offers = [new_offer] + [o for o in st.session_state.offers if o.get("source") != "driver_mode"]
            st.session_state.request_posted = True
            st.success(f"✅ Sent offer of **PKR {new_offer['fare']:,.0f}**! Switch to **Shipper** tab to see & accept your bid.")

# ------------------------------------------------------------------
# Explainability Panel — Real Exact Ridge+ W3 Factor Breakdown
# ------------------------------------------------------------------
with st.expander("🔍 Why this AI fair fare? (Exact model explanation)"):
    st.markdown(
        f"**Model:** `{art['model_name']}` · **Held-out test MAPE:** `{art['test_mape_pct']:.2f}%` · "
        f"**Typical baseline booking:** `PKR {exp['base_typical_fare_pkr']:,.0f}`"
    )
    bdf = pd.DataFrame(exp["breakdown"])[["factor", "multiplier", "pct_vs_typical"]]
    bdf.columns = ["Price Factor", "Multiplier (×)", "Effect vs Typical (%)"]
    st.dataframe(bdf, use_container_width=True, hide_index=True)
    st.caption(
        "Privacy by design: Pickup/drop-off city names and cargo type are shown for booking clarity "
        "but intentionally excluded from the ML model because Week 2/3 ablation proved they add zero accuracy."
    )

st.markdown(
    '<div class="lw-footer">'
    '<b>LOADWAY</b> · NUTECH Dept. of Software Engineering · Data Science Final CCP (Nihal Raza, F23608053)<br>'
    'Fair-fare estimates & explanations come live from trained <code>Ridge+ W3</code> (synthetic data, seed 42). '
    'Simulated driver bids are for interactive demo only.'
    '</div>',
    unsafe_allow_html=True,
)

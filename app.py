"""LOADWAY — Enterprise Freight Dispatch & Fair-Fare Intelligence Platform.

Agency-grade obsidian black (#09090B) and signature orange (#FC8B00) dashboard
with zero emoji icons, live Ridge+ W3 inference, corridor visualization, payload
utilization tracking, exact factor attribution bars, and two-sided bidding.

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

# Design Tokens — Obsidian Black & Signature LOADWAY Orange
ORANGE = "#FC8B00"
ORANGE_HI = "#FFA126"
ORANGE_LO = "#D97500"
BG = "#09090B"
SURFACE = "#111113"
SURFACE_2 = "#17171A"
BORDER = "#242429"
BORDER_HI = "#323238"
TEXT = "#FAFAFA"
TEXT_2 = "#D4D4D8"
MUTED = "#A1A1AA"
DIM = "#71717A"

OK_TX, OK_BG, OK_BD = "#4ADE80", "rgba(34,197,94,0.12)", "rgba(34,197,94,0.34)"
WN_TX, WN_BG, WN_BD = "#FBBF24", "rgba(245,158,11,0.12)", "rgba(245,158,11,0.34)"
ER_TX, ER_BG, ER_BD = "#F87171", "rgba(239,68,68,0.12)", "rgba(239,68,68,0.34)"

CITIES = [
    "Lahore", "Islamabad", "Rawalpindi", "Karachi", "Faisalabad",
    "Multan", "Peshawar", "Quetta", "Sialkot", "Hyderabad",
]

CARGO_TYPES = [
    "General Goods", "Food & Grocery", "Construction Material",
    "Machinery", "Textile", "Furniture", "Agricultural Produce", "Electronics",
]

VEHICLE_META = {
    "Suzuki Pickup":     {"cap_kg": 1000,  "short": "Pickup",     "default_wt": 700,   "class_code": "LCV-1T"},
    "Shehzore":          {"cap_kg": 3000,  "short": "Shehzore",   "default_wt": 1800,  "class_code": "MCV-3T"},
    "Mazda":             {"cap_kg": 5000,  "short": "Mazda",      "default_wt": 3200,  "class_code": "MCV-5T"},
    "6-Wheeler Truck":   {"cap_kg": 10000, "short": "6-Wheeler",  "default_wt": 6000,  "class_code": "HCV-10T"},
    "10-Wheeler Truck":  {"cap_kg": 20000, "short": "10-Wheeler", "default_wt": 12000, "class_code": "HCV-20T"},
    "Trailer":           {"cap_kg": 30000, "short": "Trailer",    "default_wt": 20000, "class_code": "ART-30T"},
}

# Approximate stylized corridor positions on a clean 400x108 SVG canvas
CITY_POS = {
    "Peshawar": (125, 22), "Islamabad": (175, 26), "Rawalpindi": (190, 34),
    "Sialkot": (248, 34), "Lahore": (262, 50), "Faisalabad": (212, 58),
    "Multan": (170, 74), "Quetta": (78, 70), "Hyderabad": (132, 92), "Karachi": (96, 98),
}

DRIVER_POOL = [
    {"name": "Muhammad Usman", "rating": 4.9, "trips": 312, "eta": 8,  "plate": "LEA-4821", "spec": "Flatbed, tarp & lashing",   "verified": True},
    {"name": "Bilal Ahmed",    "rating": 4.9, "trips": 428, "eta": 6,  "plate": "FSD-7742", "spec": "Express highway dispatch",   "verified": True},
    {"name": "Tariq Mahmood",  "rating": 4.8, "trips": 247, "eta": 11, "plate": "ISB-9104", "spec": "Covered body, GPS tracked",  "verified": True},
    {"name": "Imran Qureshi",  "rating": 4.7, "trips": 189, "eta": 14, "plate": "RWP-3357", "spec": "Heavy straps, loader team",  "verified": True},
]

st.set_page_config(
    page_title="LOADWAY — Freight Fair-Fare Intelligence",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


def img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii") if path.exists() else ""


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def round_pkr(val: float, step: int = 100) -> int:
    return max(500, int(round(val / step) * step))


def fare_status(offer: float, fair: float):
    diff_pct = (offer - fair) / fair * 100.0
    if diff_pct < -15.0:
        return "BELOW RANGE", ER_TX, ER_BG, ER_BD, "Likely to draw higher counter-offers", diff_pct
    if diff_pct < -5.0:
        return "SLIGHTLY LOW", WN_TX, WN_BG, WN_BD, "Below fair midpoint; slower matching", diff_pct
    if diff_pct <= 15.0:
        return "FAIR MARKET", OK_TX, OK_BG, OK_BD, "Aligned with recommended 15% band", diff_pct
    return "PREMIUM", OK_TX, OK_BG, OK_BD, "High incentive for immediate dispatch", diff_pct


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
    offers = [
        {
            "id": f"CAR-{i+1}",
            "name": d["name"],
            "rating": d["rating"],
            "trips": d["trips"],
            "eta": d["eta"],
            "plate": d["plate"],
            "spec": d["spec"],
            "fare": int(bid),
            "status": "pending",
            "source": "sim",
        }
        for i, (d, bid) in enumerate(zip(DRIVER_POOL, targets))
    ]
    return sorted(offers, key=lambda x: x["fare"])


def corridor_svg(origin: str, dest: str, distance_km: float) -> str:
    x1, y1 = CITY_POS.get(origin, (100, 62))
    x2, y2 = CITY_POS.get(dest, (300, 62))
    if (x1, y1) == (x2, y2):
        x2 = min(360, x1 + 90)
    mx, my = (x1 + x2) / 2, min(y1, y2) - 22
    my = max(14, my)
    # Faint background network nodes
    dots = "".join(
        f'<circle cx="{px}" cy="{py}" r="2.2" fill="#2C2C34"/>'
        for cname, (px, py) in CITY_POS.items() if cname not in (origin, dest)
    )
    return (
        '<svg viewBox="0 0 360 118" width="100%" height="118" xmlns="http://www.w3.org/2000/svg" '
        'style="display:block;border-radius:8px;background:#0C0C0E;border:1px solid #202026">'
        '<defs>'
        '<pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">'
        '<path d="M 24 0 L 0 0 0 24" fill="none" stroke="#18181D" stroke-width="0.8"/>'
        '</pattern>'
        '</defs>'
        '<rect width="360" height="118" fill="url(#grid)"/>'
        f'{dots}'
        f'<path d="M {x1} {y1} Q {mx:.1f} {my:.1f} {x2} {y2}" fill="none" stroke="{ORANGE}" '
        'stroke-width="2.2" stroke-dasharray="5 4" stroke-linecap="round"/>'
        f'<circle cx="{x1}" cy="{y1}" r="7" fill="rgba(252,139,0,0.22)"/>'
        f'<circle cx="{x1}" cy="{y1}" r="3.8" fill="{ORANGE}" stroke="#09090B" stroke-width="1.2"/>'
        f'<rect x="{x2-4}" y="{y2-4}" width="8" height="8" rx="1.5" fill="#FFFFFF" stroke="{ORANGE}" stroke-width="1.6"/>'
        f'<text x="{x1}" y="{min(112, y1+14)}" font-family="Inter,sans-serif" font-size="9.5" font-weight="700" fill="#E4E4E7" text-anchor="middle">{origin}</text>'
        f'<text x="{x2}" y="{min(112, y2+14)}" font-family="Inter,sans-serif" font-size="9.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">{dest}</text>'
        f'<rect x="{mx-31:.1f}" y="{my-9:.1f}" width="62" height="18" rx="9" fill="#18181B" stroke="{ORANGE}" stroke-width="1"/>'
        f'<text x="{mx:.1f}" y="{my+3.5:.1f}" font-family="Inter,sans-serif" font-size="9" font-weight="700" fill="{ORANGE}" text-anchor="middle">{distance_km:,.0f} km</text>'
        '</svg>'
    )


def attribution_bars_html(breakdown: list) -> str:
    max_abs = max((abs(b["pct_vs_typical"]) for b in breakdown), default=10.0)
    max_abs = max(max_abs, 10.0)
    rows = []
    for b in breakdown:
        pct = float(b["pct_vs_typical"])
        mult = float(b["multiplier"])
        w = min(100.0, abs(pct) / max_abs * 100.0)
        bar_col = ORANGE if pct >= 0 else "#52525B"
        val_col = ORANGE if pct >= 0 else TEXT_2
        rows.append(
            f'<div class="lw-attr-row">'
            f'  <div class="lw-attr-lbl">{b["factor"]}</div>'
            f'  <div class="lw-attr-track">'
            f'    <div class="lw-attr-fill" style="width:{w:.1f}%;background:{bar_col}"></div>'
            f'  </div>'
            f'  <div class="lw-attr-val" style="color:{val_col}">{mult:.2f}x ({pct:+.1f}%)</div>'
            f'</div>'
        )
    return "".join(rows)


# ------------------------------------------------------------------
# Agency-Grade Obsidian Black & Signature Orange Stylesheet
# ------------------------------------------------------------------
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

  html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: {TEXT};
    -webkit-font-smoothing: antialiased;
  }}
  .stApp {{
    background-color: {BG};
  }}
  .block-container {{
    max-width: 1200px;
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
  }}
  #MainMenu, footer, header {{ visibility: hidden; height: 0; }}

  /* Form labels */
  label, div[data-testid="stWidgetLabel"] p, .stCheckbox label p {{
    color: {TEXT_2} !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.015em;
  }}

  /* Top Enterprise Nav */
  .lw-nav {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 13px 22px;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    margin-bottom: 14px;
    position: relative;
    overflow: hidden;
  }}
  .lw-nav::after {{
    content: "";
    position: absolute;
    left: 0; bottom: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, {ORANGE} 0%, rgba(252,139,0,0.22) 55%, transparent 100%);
  }}
  .lw-nav-left {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .lw-logo {{
    width: 42px;
    height: 42px;
    border-radius: 8px;
    display: block;
    box-shadow: 0 0 0 1px rgba(252,139,0,0.45);
  }}
  .lw-wordmark {{
    font-size: 1.22rem;
    font-weight: 800;
    letter-spacing: 0.11em;
    color: #FFFFFF;
    line-height: 1.05;
  }}
  .lw-tagline {{
    font-size: 0.73rem;
    color: {MUTED};
    font-weight: 500;
    margin-top: 2px;
  }}
  .lw-nav-right {{
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
  }}
  .lw-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 6px;
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    font-size: 0.70rem;
    font-weight: 600;
    color: {TEXT_2};
    letter-spacing: 0.03em;
    font-variant-numeric: tabular-nums;
  }}
  .lw-chip-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: {ORANGE};
  }}

  /* 4-Column Executive KPI Strip */
  .lw-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 18px;
  }}
  .lw-kpi {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 13px 16px;
  }}
  .lw-kpi.accent {{
    border-color: rgba(252,139,0,0.55);
    background: linear-gradient(180deg, rgba(252,139,0,0.08) 0%, {SURFACE} 100%);
  }}
  .lw-kpi-lbl {{
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: {DIM};
  }}
  .lw-kpi-val {{
    font-size: 1.38rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-top: 4px;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }}
  .lw-kpi.accent .lw-kpi-val {{ color: {ORANGE}; }}
  .lw-kpi-sub {{
    font-size: 0.71rem;
    color: {MUTED};
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
  }}

  /* Section Headings */
  .lw-sec-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 8px;
    margin-bottom: 12px;
    border-bottom: 1px solid {BORDER};
  }}
  .lw-sec-title {{
    font-size: 0.88rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.01em;
  }}
  .lw-sec-step {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 700;
    color: {ORANGE};
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}

  /* Generic Surface Card */
  .lw-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
  }}

  /* Payload Utilization Bar */
  .lw-util-wrap {{
    margin-top: 10px;
    padding: 11px 14px;
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 8px;
  }}
  .lw-util-head {{
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: {MUTED};
    margin-bottom: 6px;
    font-variant-numeric: tabular-nums;
  }}
  .lw-util-head b {{ color: #FFFFFF; font-weight: 700; }}
  .lw-util-track {{
    height: 6px;
    border-radius: 3px;
    background: #27272A;
    overflow: hidden;
  }}
  .lw-util-fill {{
    height: 6px;
    border-radius: 3px;
  }}

  /* Gauge */
  .lw-gauge-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
  }}
  .lw-gauge-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .lw-gauge-track {{
    position: relative;
    height: 6px;
    border-radius: 3px;
    background: #27272A;
  }}
  .lw-gauge-band {{
    position: absolute;
    left: 27%;
    width: 46%;
    height: 6px;
    background: rgba(252,139,0,0.30);
    border-left: 1px solid {ORANGE};
    border-right: 1px solid {ORANGE};
  }}
  .lw-gauge-mid {{
    position: absolute;
    left: 50%;
    top: -4px;
    width: 2px;
    height: 14px;
    background: #FAFAFA;
    transform: translateX(-50%);
  }}
  .lw-gauge-pin {{
    position: absolute;
    top: -5px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: {ORANGE};
    border: 2.5px solid {BG};
    box-shadow: 0 0 0 1.5px {ORANGE};
    transform: translateX(-50%);
  }}
  .lw-gauge-axis {{
    display: flex;
    justify-content: space-between;
    font-size: 0.67rem;
    color: {DIM};
    margin-top: 8px;
    font-variant-numeric: tabular-nums;
  }}

  /* Factor Attribution Bars */
  .lw-attr-row {{
    display: grid;
    grid-template-columns: 158px 1fr 98px;
    align-items: center;
    gap: 10px;
    margin-bottom: 7px;
  }}
  .lw-attr-lbl {{
    font-size: 0.74rem;
    color: {TEXT_2};
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .lw-attr-track {{
    height: 6px;
    background: #222228;
    border-radius: 3px;
    overflow: hidden;
  }}
  .lw-attr-fill {{
    height: 6px;
    border-radius: 3px;
  }}
  .lw-attr-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 700;
    text-align: right;
    white-space: nowrap;
  }}

  /* Status Tags */
  .lw-tag {{
    display: inline-block;
    padding: 3px 8px;
    border-radius: 5px;
    font-size: 0.63rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}

  /* Carrier Offer Card */
  .lw-offer {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 10px;
    margin-bottom: 6px;
  }}
  .lw-offer.featured {{
    border-color: rgba(252,139,0,0.65);
    background: #14110B;
  }}
  .lw-offer-grid {{
    display: grid;
    grid-template-columns: 42px 1.6fr 0.7fr 0.9fr;
    align-items: center;
    gap: 14px;
  }}
  .lw-avatar {{
    width: 40px;
    height: 40px;
    border-radius: 8px;
    background: {SURFACE_2};
    border: 1px solid {BORDER_HI};
    color: {ORANGE};
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.80rem;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .lw-offer.featured .lw-avatar {{
    border-color: {ORANGE};
    background: rgba(252,139,0,0.14);
  }}
  .lw-cname {{
    font-size: 0.92rem;
    font-weight: 700;
    color: #FFFFFF;
  }}
  .lw-cmeta {{
    font-size: 0.73rem;
    color: {MUTED};
    margin-top: 2px;
  }}
  .lw-crate {{
    text-align: center;
    border-left: 1px solid {BORDER};
    border-right: 1px solid {BORDER};
    padding: 0 10px;
  }}
  .lw-crate-v {{
    font-size: 0.86rem;
    font-weight: 700;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
  }}
  .lw-crate-l {{
    font-size: 0.65rem;
    color: {DIM};
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  .lw-cprice-wrap {{ text-align: right; }}
  .lw-cprice {{
    font-size: 1.24rem;
    font-weight: 800;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }}
  .lw-cvar {{
    margin-top: 4px;
  }}

  /* Dispatch Confirmed Receipt */
  .lw-receipt {{
    background: {SURFACE};
    border: 1px solid {ORANGE};
    border-left: 4px solid {ORANGE};
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 12px;
  }}
  .lw-ref {{
    font-family: 'JetBrains Mono', monospace;
    background: {ORANGE};
    color: #09090B;
    font-weight: 700;
    font-size: 0.95rem;
    padding: 6px 14px;
    border-radius: 6px;
    letter-spacing: 0.08em;
    display: inline-block;
  }}

  /* Driver Profitability Grid */
  .lw-prof-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid {BORDER};
  }}
  .lw-prof-cell {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 9px 12px;
  }}

  /* Buttons */
  div.stButton > button[kind="primary"] {{
    background-color: {ORANGE} !important;
    color: #09090B !important;
    border: 1px solid {ORANGE} !important;
    border-radius: 7px !important;
    font-weight: 700 !important;
    font-size: 0.80rem !important;
    padding: 0.48rem 0.85rem !important;
    letter-spacing: 0.01em;
    transition: all 0.12s ease;
  }}
  div.stButton > button[kind="primary"]:hover {{
    background-color: {ORANGE_HI} !important;
    border-color: {ORANGE_HI} !important;
    color: #000000 !important;
  }}
  div.stButton > button[kind="secondary"] {{
    background-color: {SURFACE_2} !important;
    color: {TEXT_2} !important;
    border: 1px solid {BORDER_HI} !important;
    border-radius: 7px !important;
    font-weight: 600 !important;
    font-size: 0.77rem !important;
    padding: 0.44rem 0.65rem !important;
    transition: all 0.12s ease;
  }}
  div.stButton > button[kind="secondary"]:hover {{
    border-color: {ORANGE} !important;
    color: #FFFFFF !important;
    background-color: #1D150A !important;
  }}

  /* Inputs */
  div[data-baseweb="select"] > div,
  div[data-baseweb="input"] > div {{
    background-color: {SURFACE_2} !important;
    border-color: {BORDER_HI} !important;
    border-radius: 7px !important;
    color: #FFFFFF !important;
  }}
  div[data-baseweb="select"] > div:focus-within,
  div[data-baseweb="input"] > div:focus-within {{
    border-color: {ORANGE} !important;
    box-shadow: 0 0 0 1px {ORANGE} !important;
  }}
  input {{ color: #FFFFFF !important; }}

  /* Role Switcher */
  div[data-testid="stRadio"] > div {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    padding: 4px;
    border-radius: 8px;
    display: inline-flex;
    gap: 6px;
    margin-bottom: 6px;
  }}
  div[data-testid="stRadio"] label p {{
    color: #F4F4F5 !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
    letter-spacing: 0.01em;
  }}

  /* Footer */
  .lw-footer {{
    margin-top: 26px;
    padding-top: 12px;
    border-top: 1px solid {BORDER};
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.71rem;
    color: {DIM};
  }}
  .lw-footer b {{ color: {ORANGE}; font-weight: 700; }}

  @media (max-width: 900px) {{
    .lw-kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .lw-offer-grid {{ grid-template-columns: 40px 1fr; }}
  }}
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
logo_tag = f'<img class="lw-logo" src="data:image/png;base64,{logo_b64}" alt="LOADWAY">' if logo_b64 else ""

# ------------------------------------------------------------------
# Session State Defaults
# ------------------------------------------------------------------
for k, v in {
    "vehicle": "6-Wheeler Truck",
    "offer_fare": None,
    "last_sig": None,
    "offers": [],
    "request_posted": False,
    "accepted_offer": None,
    "bid_round": 1,
    "counter_target": None,
    "drv_bid": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------------------------------------------------------
# Top Navigation Bar
# ------------------------------------------------------------------
st.markdown(f"""
<div class="lw-nav">
  <div class="lw-nav-left">
    {logo_tag}
    <div>
      <div class="lw-wordmark">LOADWAY</div>
      <div class="lw-tagline">Freight Fair-Fare Pricing &amp; Dispatch Console</div>
    </div>
  </div>
  <div class="lw-nav-right">
    <span class="lw-chip"><span class="lw-chip-dot"></span>LIVE ENGINE</span>
    <span class="lw-chip">MODEL: {art['model_name']}</span>
    <span class="lw-chip">TEST MAPE: <span style="color:{ORANGE}">{art['test_mape_pct']:.2f}%</span></span>
    <span class="lw-chip">SEED: 42</span>
  </div>
</div>
""", unsafe_allow_html=True)

role = st.radio(
    "Console role",
    ["Shipper Console", "Driver Console"],
    horizontal=True,
    label_visibility="collapsed",
)
is_driver = (role == "Driver Console")

# Compute current inputs safely across role switches
pickup_val = st.session_state.get("pickup_city", "Lahore")
dropoff_val = st.session_state.get("dropoff_city", "Islamabad")
distance_val = float(st.session_state.get("dist_km", 300.0))
unknown_wt_val = bool(st.session_state.get("unk_wt", False))
weight_val = float(st.session_state.get("wt_kg", VEHICLE_META[st.session_state.vehicle]["default_wt"]))
cargo_val = st.session_state.get("cargo_type", "General Goods")
bdate_val = st.session_state.get("b_date", pd.Timestamp("2025-11-15").date())
vehicle = st.session_state.vehicle
wt_model = np.nan if unknown_wt_val else weight_val

def compute_quote(p_city, d_city, dist, veh, cargo, dt, wt_num):
    row = pd.DataFrame([{
        "trip_id": "LIVE01", "date": pd.to_datetime(dt),
        "origin": p_city, "destination": d_city,
        "vehicle_type": veh, "cargo_type": cargo,
        "distance_km": float(dist), "weight_kg": wt_num,
    }])
    w_list = EX.validate_booking_input(float(dist), wt_num, veh, art["known_vehicles"])
    e = EX.explain_single_booking(art["model"], row)
    f = round_pkr(e["predicted_fare_pkr"], 50)
    return f, round_pkr(f * 0.85, 50), round_pkr(f * 1.15, 50), e, w_list

fair_fare, band_low, band_high, exp, warns = compute_quote(
    pickup_val, dropoff_val, distance_val, vehicle, cargo_val, bdate_val, wt_model
)

sig = (vehicle, distance_val, None if unknown_wt_val else weight_val, str(bdate_val))
if st.session_state.offer_fare is None or st.session_state.last_sig != sig:
    st.session_state.offer_fare = fair_fare
    st.session_state.drv_bid = fair_fare
    st.session_state.last_sig = sig

curr_offer = int(st.session_state.offer_fare)
rate_per_km = fair_fare / max(distance_val, 1.0)
s_lbl, s_tx, s_bg, s_bd, s_msg, diff_pct = fare_status(curr_offer, fair_fare)
active_cnt = len([o for o in st.session_state.offers if o["status"] != "declined"])

# ------------------------------------------------------------------
# Executive 4-Column KPI Strip (Updates Live)
# ------------------------------------------------------------------
st.markdown(f"""
<div class="lw-kpi-grid">
  <div class="lw-kpi accent">
    <div class="lw-kpi-lbl">AI Fair-Fare Estimate</div>
    <div class="lw-kpi-val">PKR {fair_fare:,.0f}</div>
    <div class="lw-kpi-sub">Typical baseline: PKR {exp['base_typical_fare_pkr']:,.0f}</div>
  </div>
  <div class="lw-kpi">
    <div class="lw-kpi-lbl">Effective Rate</div>
    <div class="lw-kpi-val">PKR {rate_per_km:,.1f}<span style="font-size:0.78rem;color:{MUTED};font-weight:500"> /km</span></div>
    <div class="lw-kpi-sub">{VEHICLE_META[vehicle]['class_code']} &nbsp;|&nbsp; {distance_val:,.0f} km corridor</div>
  </div>
  <div class="lw-kpi">
    <div class="lw-kpi-lbl">15% Market Band</div>
    <div class="lw-kpi-val" style="font-size:1.12rem;padding-top:3px">{band_low:,.0f} – {band_high:,.0f}</div>
    <div class="lw-kpi-sub">Balanced shipper / carrier zone</div>
  </div>
  <div class="lw-kpi">
    <div class="lw-kpi-lbl">Current Offer Status</div>
    <div class="lw-kpi-val" style="font-size:1.12rem;padding-top:3px;color:{s_tx}">{diff_pct:+.1f}% vs Fair</div>
    <div class="lw-kpi-sub">{s_lbl} &nbsp;|&nbsp; {active_cnt} carrier bid(s)</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Main Two-Column Workspace
# ------------------------------------------------------------------
left_col, right_col = st.columns([1.06, 1.0], gap="large")

with left_col:
    if not is_driver:
        st.markdown('<div class="lw-sec-head"><span class="lw-sec-title">Vehicle Class</span><span class="lw-sec-step">Step 01</span></div>', unsafe_allow_html=True)
        r1 = st.columns(3, gap="small")
        r2 = st.columns(3, gap="small")
        for col, vname in zip(r1 + r2, art["known_vehicles"]):
            meta = VEHICLE_META[vname]
            sel = (st.session_state.vehicle == vname)
            with col:
                if st.button(
                    f"{meta['short']}  ({meta['cap_kg']//1000}T)",
                    key=f"veh_{vname}",
                    type="primary" if sel else "secondary",
                    width="stretch",
                ):
                    st.session_state.vehicle = vname
                    st.session_state.accepted_offer = None
                    st.rerun()

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="lw-sec-head"><span class="lw-sec-title">Shipment &amp; Corridor Specification</span><span class="lw-sec-step">Step 02</span></div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2, gap="small")
        with c1:
            pickup = st.selectbox("Origin City", CITIES, index=0, key="pickup_city")
        with c2:
            drop_idx = 1 if pickup != "Islamabad" else 0
            dropoff = st.selectbox("Destination City", CITIES, index=drop_idx, key="dropoff_city")

        c3, c4 = st.columns(2, gap="small")
        with c3:
            distance = st.number_input("Road Distance (km)", min_value=1.0, max_value=3000.0, value=300.0, step=10.0, key="dist_km")
        with c4:
            bdate = st.date_input("Dispatch Date", value=pd.Timestamp("2025-11-15").date(), key="b_date")

        c5, c6 = st.columns(2, gap="small")
        with c5:
            default_wt = VEHICLE_META[st.session_state.vehicle]["default_wt"]
            unknown_wt = st.checkbox("Weight unknown (use class median)", value=False, key="unk_wt")
            weight = st.number_input(
                f"Payload Weight (kg) — max {VEHICLE_META[st.session_state.vehicle]['cap_kg']:,}",
                min_value=50.0, max_value=60000.0, value=float(default_wt),
                step=100.0, disabled=unknown_wt, key="wt_kg",
            )
        with c6:
            cargo = st.selectbox("Cargo Category (non-pricing info)", CARGO_TYPES, index=0, key="cargo_type")

        # Update if form values changed during same run
        wt_model_now = np.nan if unknown_wt else float(weight)
        fair_fare, band_low, band_high, exp, warns = compute_quote(
            pickup, dropoff, distance, st.session_state.vehicle, cargo, bdate, wt_model_now
        )
        # Keep display vars synced
        pickup_val, dropoff_val, distance_val = pickup, dropoff, float(distance)
        unknown_wt_val, weight_val, cargo_val = unknown_wt, float(weight), cargo

        # Payload Utilization Bar
        cap_kg = VEHICLE_META[st.session_state.vehicle]["cap_kg"]
        util_pct = 0.0 if unknown_wt else (weight / cap_kg * 100.0)
        util_col = ER_TX if util_pct > 100 else (WN_TX if util_pct > 90 else ORANGE)
        util_txt = "Imputed class median" if unknown_wt else f"{weight:,.0f} / {cap_kg:,.0f} kg ({util_pct:.0f}%)"
        st.markdown(f"""
        <div class="lw-util-wrap">
          <div class="lw-util-head">
            <span>Payload Capacity Utilization</span>
            <b style="color:{'#FFFFFF' if util_pct <= 100 else ER_TX}">{util_txt}</b>
          </div>
          <div class="lw-util-track">
            <div class="lw-util-fill" style="width:{min(100.0, util_pct if not unknown_wt else 50.0):.1f}%;background:{'#52525B' if unknown_wt else util_col}"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Driver Console: Incoming Shipment & Bid Form
        wt_txt = "Imputed median" if unknown_wt_val else f"{weight_val:,.0f} kg"
        ton_km = max((weight_val / 1000.0) * distance_val, 0.1) if not unknown_wt_val else None
        pkr_per_tkm = f"PKR {curr_offer / ton_km:,.1f}" if ton_km else "N/A"
        st.markdown('<div class="lw-sec-head"><span class="lw-sec-title">Incoming Dispatch Request</span><span class="lw-sec-step">Carrier View</span></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="lw-card" style="border-left:3px solid {ORANGE}">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap">
            <div>
              <div class="lw-kpi-lbl">Assigned Corridor</div>
              <div style="font-size:1.18rem;font-weight:800;color:#FFFFFF;margin-top:3px">{pickup_val} &rarr; {dropoff_val}</div>
              <div style="font-size:0.78rem;color:{MUTED};margin-top:5px">{vehicle} ({VEHICLE_META[vehicle]['class_code']}) &nbsp;|&nbsp; {wt_txt} &nbsp;|&nbsp; {cargo_val}</div>
            </div>
            <div style="text-align:right">
              <div class="lw-kpi-lbl">Shipper Offer</div>
              <div style="font-size:1.62rem;font-weight:800;color:#FFFFFF;font-variant-numeric:tabular-nums">PKR {curr_offer:,.0f}</div>
              <span class="lw-tag" style="background:{s_bg};color:{s_tx};border:1px solid {s_bd}">{s_lbl} ({diff_pct:+.1f}%)</span>
            </div>
          </div>
          <div class="lw-prof-grid">
            <div class="lw-prof-cell">
              <div class="lw-kpi-lbl">Offer Rate / km</div>
              <div style="font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-top:2px">PKR {curr_offer / max(distance_val, 1.0):,.1f}</div>
            </div>
            <div class="lw-prof-cell">
              <div class="lw-kpi-lbl">Rate / tonne-km</div>
              <div style="font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-top:2px">{pkr_per_tkm}</div>
            </div>
            <div class="lw-prof-cell">
              <div class="lw-kpi-lbl">vs AI Fair Fare</div>
              <div style="font-size:0.96rem;font-weight:700;color:{s_tx};margin-top:2px">PKR {curr_offer - fair_fare:+,.0f}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="lw-sec-head"><span class="lw-sec-title">Submit Carrier Bid</span><span class="lw-sec-step">Bid Controls</span></div>', unsafe_allow_html=True)
        dname = st.text_input("Carrier / Driver Name", value="Apex Freight Carrier")
        dq = st.columns(4, gap="small")
        for col_b, (bl, bv) in zip(dq, [
            ("Match", curr_offer),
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
            custom_bid = st.number_input("Bid Amount (PKR)", min_value=500, max_value=1000000, value=int(st.session_state.drv_bid), step=100)
            st.session_state.drv_bid = int(custom_bid)
        with dc2:
            st.markdown("<div style='height:25px'></div>", unsafe_allow_html=True)
            if st.button("Transmit Bid", type="primary", width="stretch"):
                live_offer = {
                    "id": f"LIVE-{random.randint(100,999)}",
                    "name": dname.strip() or "Carrier Partner",
                    "rating": 4.9,
                    "trips": 124,
                    "eta": 7,
                    "plate": "LHR-2026",
                    "spec": "Submitted live from Driver Console",
                    "fare": int(st.session_state.drv_bid),
                    "status": "pending",
                    "source": "driver_mode",
                }
                st.session_state.offers = [live_offer] + [o for o in st.session_state.offers if o.get("source") != "driver_mode"]
                st.session_state.request_posted = True
                st.success(f"Bid PKR {live_offer['fare']:,.0f} transmitted. Switch to Shipper Console to review.")

with right_col:
    for w in warns:
        st.warning(f"Input Guardrail: {w}")

    # Corridor Map Card
    st.markdown('<div class="lw-sec-head"><span class="lw-sec-title">Corridor Overview</span><span class="lw-sec-step">Schematic</span></div>', unsafe_allow_html=True)
    st.markdown(corridor_svg(pickup_val, dropoff_val, distance_val), unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Offer Position Gauge Card
    pin_pct = max(4.0, min(96.0, 50.0 + (diff_pct / 30.0) * 46.0))
    st.markdown(f"""
    <div class="lw-gauge-card">
      <div class="lw-gauge-top">
        <div>
          <div class="lw-kpi-lbl">Offer Positioning vs Fair Market</div>
          <div style="font-size:0.84rem;color:{TEXT_2};margin-top:2px">{s_msg}</div>
        </div>
        <span class="lw-tag" style="background:{s_bg};color:{s_tx};border:1px solid {s_bd}">{s_lbl}</span>
      </div>
      <div class="lw-gauge-track">
        <div class="lw-gauge-band"></div>
        <div class="lw-gauge-mid"></div>
        <div class="lw-gauge-pin" style="left:{pin_pct:.1f}%"></div>
      </div>
      <div class="lw-gauge-axis">
        <span>-30%</span>
        <span>-15% ({band_low:,.0f})</span>
        <span style="color:#FFFFFF;font-weight:700">Fair ({fair_fare:,.0f})</span>
        <span>+15% ({band_high:,.0f})</span>
        <span>+30%</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Shipper Offer Controls OR Confirmation Receipt
    if not is_driver:
        if st.session_state.accepted_offer is not None:
            ao = st.session_state.accepted_offer
            ref_code = f"LW-{(ao['fare'] % 8999) + 1000}"
            st.markdown(f"""
            <div class="lw-receipt">
              <div class="lw-sec-step" style="margin-bottom:6px">Dispatch Confirmed</div>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
                <div>
                  <div style="font-size:1.85rem;font-weight:800;color:#FFFFFF;font-variant-numeric:tabular-nums">PKR {ao['fare']:,.0f}</div>
                  <div style="font-size:0.85rem;color:{TEXT_2};margin-top:4px"><b>{ao['name']}</b> &nbsp;|&nbsp; Rating {ao['rating']} &nbsp;|&nbsp; {ao['plate']}</div>
                  <div style="font-size:0.76rem;color:{MUTED};margin-top:2px">{pickup_val} &rarr; {dropoff_val} ({distance_val:,.0f} km) &nbsp;|&nbsp; ETA {ao['eta']} min</div>
                </div>
                <div style="text-align:right">
                  <div class="lw-kpi-lbl" style="margin-bottom:5px">Reference</div>
                  <div class="lw-ref">{ref_code}</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Start New Dispatch", type="primary", width="stretch"):
                st.session_state.accepted_offer = None
                st.session_state.request_posted = False
                st.session_state.offers = []
                st.rerun()
        else:
            st.markdown('<div class="lw-sec-head"><span class="lw-sec-title">Propose Offer Fare</span><span class="lw-sec-step">Step 03</span></div>', unsafe_allow_html=True)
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

            oc1, oc2 = st.columns([1.22, 1.0], gap="small")
            with oc1:
                typed_offer = st.number_input(
                    "Offer Fare (PKR)", min_value=500, max_value=1000000,
                    value=int(st.session_state.offer_fare), step=100,
                )
                st.session_state.offer_fare = int(typed_offer)
            with oc2:
                st.markdown("<div style='height:25px'></div>", unsafe_allow_html=True)
                if st.button("Broadcast Offer", type="primary", width="stretch"):
                    st.session_state.bid_round += 1
                    sim_offers = generate_driver_offers(
                        int(st.session_state.offer_fare), fair_fare, seed_val=42 + st.session_state.bid_round
                    )
                    live_bids = [o for o in st.session_state.offers if o.get("source") == "driver_mode"]
                    st.session_state.offers = live_bids + sim_offers
                    st.session_state.request_posted = True
                    st.session_state.counter_target = None
                    st.rerun()

    # Always-visible Pricing Factor Attribution Card
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="lw-card" style="margin-bottom:0">
      <div class="lw-sec-head" style="margin-bottom:10px">
        <span class="lw-sec-title">Fare Factor Attribution</span>
        <span class="lw-sec-step">Exact Log-Linear</span>
      </div>
      {attribution_bars_html(exp['breakdown'])}
      <div style="font-size:0.69rem;color:{DIM};margin-top:8px;border-top:1px solid {BORDER};padding-top:7px">
        Origin/destination labels and cargo category are excluded from model inference (zero accuracy gain; reduced location exposure).
      </div>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Full-Width Carrier Bids Feed (Shipper Mode)
# ------------------------------------------------------------------
if not is_driver and st.session_state.accepted_offer is None and st.session_state.request_posted and st.session_state.offers:
    active_offers = [o for o in st.session_state.offers if o["status"] != "declined"]
    lowest_fare = min((o["fare"] for o in active_offers), default=None)
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown(
        f'<div class="lw-sec-head">'
        f'  <span class="lw-sec-title">Carrier Bids &nbsp;({len(active_offers)} active &middot; simulated demo offers)</span>'
        f'  <span class="lw-sec-step">Step 04</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if not active_offers:
        st.info("All bids declined. Adjust your offer fare and click Broadcast Offer to solicit new bids.")
    for offer in active_offers:
        _, otx, obg, obd, _, odiff = fare_status(offer["fare"], fair_fare)
        initials = "".join(p[0] for p in offer["name"].split()[:2]).upper()
        is_live = (offer.get("source") == "driver_mode")
        is_best = (offer["fare"] == lowest_fare and not is_live)
        feat_cls = "featured" if (is_live or is_best) else ""
        badge_html = ""
        if is_live:
            badge_html = f' &nbsp;<span class="lw-tag" style="background:rgba(252,139,0,0.18);color:{ORANGE};border:1px solid {ORANGE};padding:1px 6px;font-size:0.58rem">Live Bid</span>'
        elif is_best:
            badge_html = f' &nbsp;<span class="lw-tag" style="background:{OK_BG};color:{OK_TX};border:1px solid {OK_BD};padding:1px 6px;font-size:0.58rem">Best Price</span>'

        st.markdown(f"""
        <div class="lw-offer {feat_cls}">
          <div class="lw-offer-grid">
            <div class="lw-avatar">{initials}</div>
            <div>
              <div class="lw-cname">{offer['name']}{badge_html}</div>
              <div class="lw-cmeta">{offer['plate']} &nbsp;|&nbsp; {offer['spec']} &nbsp;|&nbsp; ETA {offer['eta']} min</div>
            </div>
            <div class="lw-crate">
              <div class="lw-crate-v">{offer['rating']} / 5.0</div>
              <div class="lw-crate-l">{offer['trips']} Trips</div>
            </div>
            <div class="lw-cprice-wrap">
              <div class="lw-cprice">PKR {offer['fare']:,.0f}</div>
              <div class="lw-cvar">
                <span class="lw-tag" style="background:{obg};color:{otx};border:1px solid {obd};padding:1px 6px;font-size:0.60rem">{odiff:+.1f}% vs Fair</span>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        b1, b2, b3, _sp = st.columns([1.2, 0.85, 0.8, 2.0], gap="small")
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
            mid_bid = round_pkr((offer["fare"] + curr_offer) / 2, 100)
            cc1, cc2, _sp2 = st.columns([1.2, 0.85, 2.8], gap="small")
            with cc1:
                new_bid = st.number_input("Counter Amount (PKR)", min_value=500, max_value=1000000, value=int(mid_bid), step=100, key=f"cnt_val_{offer['id']}")
            with cc2:
                st.markdown("<div style='height:25px'></div>", unsafe_allow_html=True)
                if st.button("Send Counter", key=f"cnt_send_{offer['id']}", type="primary", width="stretch"):
                    if new_bid >= fair_fare * 0.92:
                        offer["fare"] = int(new_bid)
                        offer["spec"] = "Accepted your counter-offer"
                    else:
                        offer["fare"] = round_pkr((new_bid + offer["fare"]) / 2, 100)
                        offer["spec"] = "Countered at midpoint"
                    st.session_state.counter_target = None
                    st.rerun()

# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
st.markdown(
    '<div class="lw-footer">'
    '<div><b>LOADWAY</b> &nbsp;|&nbsp; NUTECH Department of Software Engineering &nbsp;|&nbsp; Data Science Final CCP (Nihal Raza, F23608053)</div>'
    '<div>Inference: Ridge+ W3 (trained on synthetic dataset, seed 42). Carrier bids are simulated for live demonstration.</div>'
    '</div>',
    unsafe_allow_html=True,
)

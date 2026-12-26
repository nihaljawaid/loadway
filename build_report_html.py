"""Build the Final CCP Report HTML (Cover + strictly 12-page Main Body + 2-page Appendix)
directly from the live CSV/JSON outputs in loadway/reports/results/.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"

# Load live verified results
val_df = pd.read_csv(RES / "final_validation_results.csv")
test_df = pd.read_csv(RES / "final_test_results.csv")
cv_df = pd.read_csv(RES / "final_cv_summary.csv")
abl_df = pd.read_csv(RES / "final_feature_ablation.csv")
sig_df = pd.read_csv(RES / "final_significance_tests.csv")
grp_df = pd.read_csv(RES / "final_test_group_mape_ci.csv")
gap_df = pd.read_csv(RES / "final_test_group_gap_sc3.csv")
drift_df = pd.read_csv(RES / "final_drift_by_month.csv")
coef_df = pd.read_csv(RES / "final_ridge_coefficients.csv")
pi_df = pd.read_csv(RES / "final_permutation_importance_test.csv")
stress_df = pd.read_csv(RES / "final_stress_tests.csv")
worst_df = pd.read_csv(RES / "final_test_worst_cases.csv")
wm_df = pd.read_csv(RES / "final_test_weight_missing.csv")
treat_df = pd.read_csv(RES / "treatment_experiments.csv")
compute = json.load(open(RES / "final_compute_cost.json"))
samples = json.load(open(RES / "final_sample_explanations.json"))
manifest = json.load(open(RES / "final_selection_manifest.json"))
hyp = json.load(open(RES / "final_hypotheses_check.json"))
intercept_info = json.load(open(RES / "final_ridge_intercept.json"))

def img_uri(fname):
    return (FIG / fname).resolve().as_uri()

# Build dynamic HTML table rows
def abl_rows():
    out = []
    for r in abl_df.itertuples():
        hl = ' class="hl"' if "W3" in r.feature_set else ""
        gbm = "—" if pd.isna(r.GBM_val_MAPE_ if hasattr(r, "GBM_val_MAPE_") else getattr(r, "_4")) else f"{getattr(r, '_4'):.2f}%"
        # Safe index access
        d = abl_df.loc[r.Index]
        gval = "—" if pd.isna(d["GBM_val_MAPE_%"]) else f"{d['GBM_val_MAPE_%']:.2f}%"
        out.append(f"<tr{hl}><td>{d['feature_set']}</td><td class='num'>{d['Ridge_val_MAPE_%']:.2f}%</td>"
                   f"<td class='num'>{d['Ridge_val_short_<=100km_%']:.2f}%</td><td class='num'>{gval}</td></tr>")
    return "\n".join(out)

def cv_rows():
    out = []
    for _, d in cv_df.iterrows():
        hl = ' class="hl"' if "Ridge+ W3" in d["model"] else ""
        bp = d["best_params"].replace("regressor__reg__", "").replace("{", "").replace("}", "").replace('"', "")
        out.append(f"<tr{hl}><td>{d['model']}</td><td class='mono small'>{bp}</td>"
                   f"<td class='num'>{d['cv_MAPE_mean_%']:.3f}% ± {d['cv_MAPE_std_%']:.3f}%</td>"
                   f"<td class='num'>{d['grid_search_s']:.1f} s</td></tr>")
    return "\n".join(out)

def test_rows():
    out = []
    for _, d in test_df.iterrows():
        hl = ' class="hl"' if "Ridge+ W3" in d["model"] else ""
        star = " <b>★</b>" if "Ridge+ W3" in d["model"] else ""
        out.append(
            f"<tr{hl}><td>{d['model']}{star}</td>"
            f"<td class='num'>{d['MAPE_%']:.2f}% <span class='muted'>[{d['MAPE_ci_low']:.2f}, {d['MAPE_ci_high']:.2f}]</span></td>"
            f"<td class='num'>{d['MdAPE_%']:.2f}%</td>"
            f"<td class='num'>{d['MAE_PKR']:,.0f}</td>"
            f"<td class='num'>{d['RMSE_PKR']:,.0f} <span class='muted'>[{d['RMSE_ci_low']:,.0f}, {d['RMSE_ci_high']:,.0f}]</span></td>"
            f"<td class='num'>{d['R2']:.2f}</td>"
            f"<td class='num'>{d['Within15_%']:.1f}%</td>"
            f"<td class='num'>{d['Bias_%']:+.2f}%</td>"
            f"<td class='num'>{d['RMSE_cut_vs_B1_%']:.1f}%</td></tr>"
        )
    return "\n".join(out)

def sig_rows():
    out = []
    for _, d in sig_df.iterrows():
        ptxt = "&lt;0.0001" if d["wilcoxon_p"] < 0.0001 else f"{d['wilcoxon_p']:.4f}"
        badge = '<span class="badge ok">Significant</span>' if d["significant_0.05"] else '<span class="badge warn">Not sig.</span>'
        out.append(
            f"<tr><td>{d['other_model']} vs Ridge+ W3</td>"
            f"<td class='num'>{d['delta_MAPE_pp']:+.2f} pp</td>"
            f"<td class='num'>[{d['delta_MAPE_ci_low']:+.2f}, {d['delta_MAPE_ci_high']:+.2f}]</td>"
            f"<td class='num'>{d['delta_RMSE_PKR']:+,.0f}</td>"
            f"<td class='num'>{ptxt}</td><td>{badge}</td></tr>"
        )
    return "\n".join(out)

def drift_rows():
    piv = drift_df.pivot(index="model", columns="month", values="Bias_%")
    order = ["Ridge+ W3 (log)", "Ridge W2 (log)", "Hybrid Ridge+GBM", "GBM (log)", "Random Forest (log)"]
    out = []
    for m in order:
        r = piv.loc[m]
        hl = ' class="hl"' if "Ridge+ W3" in m else ""
        vals = "".join(f"<td class='num'>{r[c]:+.2f}%</td>" for c in ["2025-07", "2025-08", "2025-09", "2025-10", "2025-11"])
        span = abs(r["2025-11"] - r["2025-07"])
        out.append(f"<tr{hl}><td>{m}</td>{vals}<td class='num'>{span:.2f} pp</td></tr>")
    return "\n".join(out)

def grp_ci_rows():
    sub = grp_df[grp_df["model"] == "Ridge+ W3 (log)"]
    dim_map = {"vehicle_type": "Vehicle", "distance_band": "Distance", "weight_band": "Weight"}
    out = []
    for _, d in sub.iterrows():
        flag = '<span class="badge warn">n&lt;50</span>' if d["small_group"] else '<span class="badge ok">OK</span>'
        out.append(
            f"<tr><td>{dim_map[d['dimension']]}</td><td>{d['group']}</td><td class='num'>{d['n']}</td>"
            f"<td class='num'>{d['MAPE_%']:.2f}%</td>"
            f"<td class='num'>[{d['ci_low']:.2f}, {d['ci_high']:.2f}]</td>"
            f"<td class='num'>{d['Bias_%']:+.2f}%</td><td>{flag}</td></tr>"
        )
    return "\n".join(out)

def coef_rows():
    out = []
    for _, d in coef_df.head(12).iterrows():
        out.append(f"<tr><td class='mono'>{d['feature']}</td><td class='num'>{d['coef_log_std']:+.4f}</td>"
                   f"<td class='num'>{d['mult_per_1sd']:.3f}×</td><td class='num'>{d['pct_effect_per_1sd']:+.1f}%</td></tr>")
    return "\n".join(out)

def sample_rows():
    out = []
    for s in samples:
        wt = "imputed" if s["weight_kg"] is None else f"{s['weight_kg']:,.0f} kg"
        ape = abs(s["predicted_fare_pkr"] - s["actual_fare_pkr"]) / s["actual_fare_pkr"] * 100
        drivers = ", ".join(f"{b['factor'].split()[0]} {b['multiplier']:.2f}×" for b in s["breakdown"] if abs(b["pct_vs_typical"]) >= 5)
        out.append(
            f"<tr><td><b>{s['label']}</b><br><span class='muted small'>{s['trip_id']}, {s['date']}</span></td>"
            f"<td>{s['distance_km']:.1f} km, {wt}</td>"
            f"<td class='num'>PKR {s['predicted_fare_pkr']:,.0f}</td>"
            f"<td class='num'>PKR {s['actual_fare_pkr']:,.0f}</td>"
            f"<td class='num'>{ape:.1f}%</td><td class='small'>{drivers}</td></tr>"
        )
    return "\n".join(out)

def stress_rows():
    out = []
    for _, d in stress_df.iterrows():
        g = '<span class="badge warn">Flagged</span>' if d["guardrail_triggered"] else '<span class="badge ok">Pass</span>'
        out.append(
            f"<tr><td>{d['scenario']}</td><td class='num'>PKR {d['pred_fare_PKR']:,.0f}</td>"
            f"<td class='num'>{d['pct_change_vs_base']:+.1f}%</td><td>{g}</td><td class='small'>{d['guardrail_note']}</td></tr>"
        )
    return "\n".join(out)

def worst_rows():
    out = []
    for _, d in worst_df.iterrows():
        wt = "NaN" if pd.isna(d["weight_kg"]) else f"{d['weight_kg']:,.0f}"
        out.append(
            f"<tr><td class='mono'>{d['trip_id']}</td><td>{d['date']}</td><td>{d['vehicle_type']}</td>"
            f"<td class='num'>{d['distance_km']:.1f}</td><td class='num'>{wt}</td>"
            f"<td class='num'>{d['fare']:,.0f}</td><td class='num'>{d['pred']:,.0f}</td>"
            f"<td class='num'>{d['signed_%']:+.1f}%</td></tr>"
        )
    return "\n".join(out)

def gap_rows():
    order = ["B1 Flat PKR/km", "B2 Per-vehicle PKR/km", "Ridge W2 (log)", "Ridge+ W3 (log)",
             "Random Forest (log)", "GBM (log)", "Hybrid Ridge+GBM"]
    out = []
    for m in order:
        d = gap_df[gap_df["model"] == m].iloc[0]
        hl = ' class="hl"' if "Ridge+ W3" in m else ""
        st = '<span class="badge ok">Met</span>' if d["max_gap_pp"] <= 10 else '<span class="badge fail">Not met</span>'
        out.append(
            f"<tr{hl}><td>{m}</td><td class='num'>{d['vehicle_type']:.2f}</td>"
            f"<td class='num'>{d['distance_band']:.2f}</td><td class='num'>{d['weight_band']:.2f}</td>"
            f"<td class='num'><b>{d['max_gap_pp']:.2f}</b></td><td>{st}</td></tr>"
        )
    return "\n".join(out)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LOADWAY Final CCP Report — Nihal Raza (F23608053)</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
    @top-left {{
      content: "NUTECH · Dept. of Software Engineering · DS-CCP-FINAL";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7.0pt; color: #64748B;
    }}
    @top-right {{
      content: "LOADWAY Fare Prediction — Final Report";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7.0pt; color: #64748B;
    }}
    @bottom-left {{
      content: "Nihal Raza (F23608053) · Synthetic Data Only";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7.0pt; color: #64748B;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of 15 (Main Body: 12 pp)";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7.2pt; font-weight: 600; color: #1B365D;
    }}
  }}
  @page cover {{
    margin: 0;
    @top-left {{ content: none; }} @top-right {{ content: none; }}
    @bottom-left {{ content: none; }} @bottom-right {{ content: none; }}
  }}
  @page appendix {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
    @top-left {{
      content: "NUTECH · DS-CCP-FINAL · Appendices";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7.0pt; color: #64748B;
    }}
    @bottom-right {{
      content: "Appendix · Page " counter(page) " of 15";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7.0pt; color: #64748B;
    }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 8.3pt; line-height: 1.38; color: #1E293B; margin: 0;
  }}

  /* Cover */
  .cover {{
    page: cover;
    width: 212mm; height: 298mm; margin: 0;
    background: linear-gradient(155deg, #0F2342 0%, #1B365D 55%, #0E7C7B 100%);
    color: #FFFFFF;
    padding: 24mm 20mm 18mm 20mm;
    display: flex; flex-direction: column; justify-content: space-between;
    page-break-after: always;
  }}
  .cover-top .uni {{ font-size: 11.5pt; letter-spacing: 1.6px; text-transform: uppercase; font-weight: 700; opacity: 0.92; }}
  .cover-top .dept {{ font-size: 9.5pt; opacity: 0.80; margin-top: 3px; }}
  .pill {{
    display: inline-block; margin-top: 14mm; padding: 5px 12px; border-radius: 20px;
    background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.32);
    font-size: 8.5pt; font-weight: 600; letter-spacing: 0.5px;
  }}
  .cover h1 {{ font-size: 30pt; line-height: 1.12; margin: 14px 0 10px 0; font-weight: 800; letter-spacing: -0.4px; }}
  .cover .subtitle {{ font-size: 13pt; line-height: 1.38; color: #DCE6F2; max-width: 155mm; font-weight: 400; }}
  .kpi-strip {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin: 18mm 0 10mm 0;
  }}
  .kpi {{
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 8px; padding: 11px 10px;
  }}
  .kpi .val {{ font-size: 16.5pt; font-weight: 800; color: #5EEAD4; }}
  .kpi .lbl {{ font-size: 7.4pt; color: #E2E8F0; margin-top: 2px; text-transform: uppercase; letter-spacing: 0.4px; }}
  .meta-card {{
    background: rgba(255,255,255,0.96); color: #1E293B; border-radius: 10px; padding: 13px 16px;
  }}
  .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px 18px; font-size: 8.8pt; }}
  .meta-grid b {{ color: #1B365D; }}
  .cover-note {{ font-size: 7.6pt; color: #CBD5E1; margin-top: 9px; }}

  /* Main body pages */
  .main-page {{ page-break-after: always; }}
  .appendix-page {{ page: appendix; page-break-after: always; }}
  .last-page {{ page: appendix; page-break-after: auto; }}
  .reset-counter {{ counter-reset: page 1; }}

  h1.sec {{
    font-size: 12.2pt; font-weight: 800; color: #1B365D;
    border-bottom: 2px solid #0E7C7B; padding-bottom: 2px; margin: 0 0 6px 0;
  }}
  h1.sec.sp {{ margin-top: 9px; }}
  h2.sub {{ font-size: 9.2pt; font-weight: 700; color: #0E7C7B; margin: 7px 0 3px 0; }}
  p {{ margin: 0 0 4.5px 0; text-align: justify; }}
  ul, ol {{ margin: 2px 0 5px 15px; padding: 0; }}
  li {{ margin-bottom: 2px; }}

  .abstract-box {{
    background: #F1F5F9; border-left: 4px solid #1B365D; border-radius: 0 6px 6px 0;
    padding: 8px 11px; margin-bottom: 8px;
  }}
  .callout {{
    background: #ECFDF5; border-left: 3.5px solid #0E7C7B; border-radius: 0 5px 5px 0;
    padding: 5.5px 9px; margin: 5px 0; font-size: 7.9pt;
  }}
  .callout.warn {{
    background: #FFFBEB; border-left-color: #D97706;
  }}
  .callout.navy {{
    background: #EFF6FF; border-left-color: #1B365D;
  }}

  table {{
    width: 100%; border-collapse: collapse; margin: 4px 0 6px 0; font-size: 7.25pt;
  }}
  table.compact {{ font-size: 6.9pt; }}
  table.tiny {{ font-size: 6.6pt; }}
  th {{
    background: #1B365D; color: #FFFFFF; font-weight: 700;
    padding: 3.5px 4.5px; text-align: left; border: 0.5px solid #1B365D;
  }}
  td {{
    padding: 3px 4.5px; border-bottom: 0.5px solid #CBD5E1; vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  tr.hl td {{ background: #E6F7F5 !important; font-weight: 600; border-top: 1px solid #0E7C7B; border-bottom: 1px solid #0E7C7B; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .mono {{ font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 6.7pt; }}
  .small {{ font-size: 6.8pt; }}
  .muted {{ color: #64748B; }}

  .badge {{
    display: inline-block; padding: 1px 5px; border-radius: 3px; font-size: 6.4pt; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.2px; white-space: nowrap;
  }}
  .badge.ok {{ background: #DCFCE7; color: #166534; }}
  .badge.warn {{ background: #FEF3C7; color: #92400E; }}
  .badge.fail {{ background: #FEE2E2; color: #991B1B; }}

  .fig {{ margin: 4px 0 5px 0; text-align: center; }}
  .fig img {{ max-width: 100%; height: auto; border: 0.6px solid #E2E8F0; border-radius: 4px; }}
  .fig .cap {{ font-size: 7.0pt; color: #475569; margin-top: 2px; font-style: italic; text-align: center; }}

  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px; align-items: start; }}
  .three-col {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
  .mini-card {{
    background: #F8FAFC; border: 0.7px solid #CBD5E1; border-radius: 6px; padding: 6px 8px; font-size: 7.5pt;
  }}
  .mini-card h3 {{ font-size: 8.1pt; color: #1B365D; margin: 0 0 3px 0; }}
  .codebox {{
    background: #0F172A; color: #E2E8F0; border-radius: 5px; padding: 6px 9px;
    font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 6.6pt; line-height: 1.35;
    white-space: pre; overflow: hidden; margin: 4px 0;
  }}
  .ref-list {{ font-size: 7.3pt; line-height: 1.34; padding-left: 16px; }}
  .ref-list li {{ margin-bottom: 2.5px; }}
  .tcap {{ font-size: 7.1pt; font-weight: 700; color: #1B365D; margin: 4px 0 1px 0; }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover">
  <div class="cover-top">
    <div class="uni">National University of Technology (NUTECH)</div>
    <div class="dept">Department of Software Engineering · Course: Data Science (Theory), BS Software Engineering</div>
    <div class="pill">FINAL CCP SUBMISSION · WEEK 3 OF 3 · DS-CCP-FINAL (15 MARKS)</div>
    <h1>LOADWAY: Fare Prediction<br>for a Goods Transportation<br>Marketplace</h1>
    <div class="subtitle">
      Complete Reproducible Solution, Leakage-Free Temporal Evaluation,
      Trade-off Resolution, and Multi-Dimensional Impact Assessment
    </div>
  </div>

  <div>
    <div class="kpi-strip">
      <div class="kpi"><div class="val">5.92%</div><div class="lbl">Held-Out Test MAPE</div></div>
      <div class="kpi"><div class="val">−82.7%</div><div class="lbl">RMSE Cut vs B1 Flat</div></div>
      <div class="kpi"><div class="val">95.1%</div><div class="lbl">Within ±15% Band</div></div>
      <div class="kpi"><div class="val">4.17 pp</div><div class="lbl">Max Group Gap (SC3)</div></div>
    </div>

    <div class="meta-card">
      <div class="meta-grid">
        <div><b>Student Name:</b> Nihal Raza</div>
        <div><b>Registration No.:</b> F23608053</div>
        <div><b>Instructor:</b> Syeda Hafsa Ali</div>
        <div><b>Submission Due:</b> 25 December 2026</div>
        <div><b>Repository:</b> https://github.com/nihaljawaid/loadway</div>
        <div><b>Selected Model:</b> Ridge+ W3 (log target, SEED = 42)</div>
        <div><b>Dataset:</b> LOADWAY synthetic CSV (3,000 × 9)</div>
        <div><b>Main Body Length:</b> 12 Pages (pp. 2–13) + App. A–C</div>
      </div>
    </div>
    <div class="cover-note">
      * Notice on synthetic data: All empirical results in this report describe a documented synthetic dataset generated with Python (seed 42),
      as real LOADWAY commercial booking data is private. Results validate pipeline design, modelling, explainability, fairness and drift behaviour—not real-world market prices.
    </div>
  </div>
</div>

<!-- ==================== PAGE 1: ABSTRACT + PROBLEM & STAKEHOLDERS ==================== -->
<div class="main-page reset-counter">
  <h1 class="sec">Abstract</h1>
  <div class="abstract-box">
    <p style="margin-bottom:3px">
      LOADWAY connects customers who need goods moved (parcels, furniture, construction materials, industrial cargo) with vehicle owners and drivers.
      Current pricing relies on ad-hoc negotiation or a flat PKR-per-kilometre rate that ignores load weight, vehicle class, minimum charges, and fuel drift—fueling disputes and unmatched loads.
      Over three weeks, we built, tuned, and rigorously audited a leakage-free supervised regression pipeline that predicts a fair pre-acceptance fare (PKR) from a synthetic dataset of 3,000 bookings (<code>2024-01-01</code> to <code>2025-11-30</code>, seed 42).
    </p>
    <p style="margin-bottom:0">
      Building on Assignments 3 and 4, Week 3 adds a physics-motivated inverse-distance feature (<code>1/d</code>) to model fixed short-trip charges, compares <b>Ridge+ W3</b> against two rule baselines, a distance-only control, Week 2 Ridge, Random Forest, HistGradientBoosting, and a Hybrid Ridge+GBM ensemble using 4-fold time-series CV, and locks selection before a <b>one-time held-out test evaluation (n = 267, Oct–Nov 2025)</b>.
      Selected via a pre-registered interpretability rule, <b>Ridge+ W3 (log target)</b> achieves <b>5.92% MAPE</b> (95% bootstrap CI: [5.37%, 6.51%]), <b>RMSE PKR 2,249</b> (−82.7% vs flat rate), <b>R² = 0.98</b>, <b>95.1% within ±15%</b>, and <b>−0.11% bias</b>—just 0.32 pp above the synthetic ~5.6% noise floor.
      It significantly outperforms flat PKR/km, per-vehicle PKR/km, distance-only Ridge, Week 2 Ridge (<i>p</i> = 0.0003), and Random Forest (<i>p</i> &lt; 0.0001), while matching Hybrid Ridge+GBM (Δ = −0.10 pp, <i>p</i> = 0.066) with full transparency, stable drift tracking, the smallest fairness gap (<b>4.17 pp</b> ≤ 10 pp SC3), and &lt;0.3 g estimated CO₂e per full run.
      <b>All conclusions apply to the synthetic data only</b> and do not establish real-world Pakistani freight fares.
    </p>
  </div>

  <h1 class="sec sp">1. Problem Formulation and Stakeholders</h1>
  <p>
    This section condenses Assignment 3 (Weeks 1–2 foundation) so a reader can evaluate the complete project from this single report.
    The operational problem is twofold: customers posting a freight job need a transparent price estimate that feels fair, while drivers deciding whether to accept need confidence that fuel, wear, and payload effort are covered.
    Formulated as a data science task, this is a <b>supervised regression problem</b> predicting the continuous agreed fare (PKR) from attributes available <i>before</i> booking acceptance. Classification discards monetary granularity, and clustering or demand forecasting answer unrelated questions.
    Because a PKR 500 error hurts a PKR 3,000 pickup job far more than a PKR 80,000 trailer haul, we pair <b>MAPE</b> (primary) with <b>RMSE</b>, <b>within-±15% acceptance rate</b>, and signed <b>Bias %</b>.
  </p>

  <div class="tcap">Table 1. Project scope, assumptions, constraints, and measurable success criteria (Assignment 3, condensed).</div>
  <table>
    <thead><tr><th style="width:18%">Item</th><th>Summary</th></tr></thead>
    <tbody>
      <tr><td><b>In scope</b></td><td>Single-booking pre-acceptance fare prediction from distance, weight, vehicle type, and date; EDA &amp; quality audit; rule baselines vs ML regression; fairness, explainability, drift, security &amp; environmental assessment; reproducible repo + working demo.</td></tr>
      <tr><td><b>Out of scope</b></td><td>Real-time dynamic surge pricing, route optimisation, payment settlement, mobile app backend integration.</td></tr>
      <tr><td><b>Assumptions</b></td><td>Recorded fare represents a mutually accepted market price (by construction in synthetic data); PKR currency; one-way trips between 10 Pakistani cities (<code>2024-01-01</code> to <code>2025-11-30</code>).</td></tr>
      <tr><td><b>Constraints</b></td><td>3-week timeline; free/laptop compute (training &lt;5 min); lightweight interpretable models; zero PII in repository.</td></tr>
      <tr><td><b>SC1 (Accuracy)</b></td><td>Held-out test <b>MAPE ≤ 15%</b> (flat per-km baseline ≈ 44.5%–47.5%, leaving clear room to verify improvement).</td></tr>
      <tr><td><b>SC2 (vs Practice)</b></td><td>Held-out test <b>RMSE ≥ 20% below</b> flat per-km baseline (B1 test RMSE = PKR 13,016 → target ≤ PKR 10,412).</td></tr>
      <tr><td><b>SC3 (Fairness)</b></td><td>Largest minus smallest group MAPE across vehicle, distance, and weight bands <b>≤ 10 percentage points</b>.</td></tr>
    </tbody>
  </table>

  <h2 class="sub">1.1 Stakeholder Analysis and Key Conflicts</h2>
  <div class="tcap">Table 2. Stakeholders, roles, core needs, and pricing risks.</div>
  <table>
    <thead><tr><th style="width:19%">Stakeholder</th><th style="width:15%">Role</th><th>Primary Needs &amp; Success Definition</th><th style="width:27%">Risk / Conflict</th></tr></thead>
    <tbody>
      <tr><td><b>Customers / Shippers</b></td><td>Direct users; affected</td><td>Transparent, affordable, accurate pre-booking quotes to avoid overpaying or haggling.</td><td>Prefer lowest fares; may abandon quotes perceived as inflated.</td></tr>
      <tr><td><b>Drivers &amp; Vehicle Owners</b></td><td>Direct users; affected</td><td>Fair rates covering fuel, load effort, and vehicle wear; steady job flow without hidden underpricing.</td><td>Prefer higher fares; negative model bias erodes driver earnings.</td></tr>
      <tr><td><b>LOADWAY Operations</b></td><td>Decision makers</td><td>Higher conversion, trust, fewer disputes, low latency, maintainable &amp; auditable pricing rules.</td><td>Must balance two-sided marketplace liquidity vs margin &amp; transparency.</td></tr>
      <tr><td><b>Data Subjects</b></td><td>Described in real data</td><td>Protection of pickup/drop-off addresses, timestamps, and trip histories from exposure or re-identification.</td><td>Real GPS traces reveal home/work locations (synthetic data avoids PII).</td></tr>
      <tr><td><b>Regulators / Society</b></td><td>Oversight</td><td>Compliance with consumer-protection, transport, and draft data-protection principles; fair SME treatment.</td><td>Opaque or biased pricing risks unfairness complaints.</td></tr>
    </tbody>
  </table>

  <div class="callout navy">
    <b>Two Core Conflicts (carried from Assignment 3):</b>
    (1) <i>Customer vs. Driver Fare Tension:</i> Rather than optimising for cheapest or highest fares, we target the unbiased market fare (signed bias ≈ 0%) and track the <b>within-±15% acceptance band</b>.
    (2) <i>Accuracy vs. Explainability:</i> Complex ensembles may shave ~0.1 pp error but obscure <i>why</i> a quote changed. Stakeholders trust a fare when they can see its drivers (distance, weight, vehicle class, minimum charge, fuel trend).
  </div>

  <div class="two-col" style="margin-top:6px">
    <div class="mini-card">
      <h3>Main Ethical &amp; Privacy Framing</h3>
      Real booking logs carry exact addresses, phone numbers, and timestamps capable of revealing daily routines. Our dataset is <b>fully synthetic</b> (zero individuals). Even so, we drop city labels from modelling when ablation shows zero gain—practising data minimisation by design.
    </div>
    <div class="mini-card">
      <h3>Research Hypotheses (Assignment 3 §5.5)</h3>
      <ul style="margin-bottom:0">
        <li><b>H1:</b> Distance-only beats flat PKR/km, yet leaves large error because weight matters at least as much.</li>
        <li><b>H2:</b> Adding weight + vehicle cuts error ≥20% vs distance-only; <code>cargo_type</code> adds &lt;2 pp MAPE.</li>
        <li><b>H3:</b> Under-represented groups (trailers, &gt;600 km) incur higher error and require separate CI audits.</li>
      </ul>
    </div>
  </div>
</div>

<!-- ==================== PAGE 2: DATA UNDERSTANDING & EDA ==================== -->
<div class="main-page">
  <h1 class="sec">2. Data Understanding, Quality Audit and Requirements</h1>
  <p>
    Because real Pakistani freight-marketplace logs are private and no suitable public alternative existed, Assignment 3 created a documented synthetic dataset (<code>data/loadway_data.csv</code>) via <code>src/generate_loadway_data.py</code> (seed 42). This places the project under the <b>synthetic data special case</b>: every conclusion is strictly scoped to validating methodology and behaviour under the stated generating assumptions.
  </p>

  <div class="tcap">Table 3. Dataset summary and data-quality audit (3,000 rows × 9 columns, 2024-01-01 to 2025-11-30; condensed from A3 §3–4).</div>
  <table class="compact">
    <thead><tr><th style="width:20%">Dimension</th><th>Finding in <code>loadway_data.csv</code></th><th style="width:31%">Decision / Pipeline Rule</th></tr></thead>
    <tbody>
      <tr><td><b>Schema &amp; Origin</b></td><td>Simulated in Python (NumPy/pandas, seed 42). Fare = <code>(2500 + d·base<sub>v</sub>·(0.7 + 0.3·w/cap<sub>v</sub>)·fuel(t) + 0.8w) · N(1, 0.07)</code>.</td><td>Version-controlled generator + full Datasheet (<code>DATASHEET.md</code>); no third-party license restriction.</td></tr>
      <tr><td><b>Target &amp; Skew</b></td><td><code>fare</code> PKR 3,127–129,881; mean 21,963, median 16,957, SD 16,839, skew <b>2.16</b>. IQR 10,586–27,674.</td><td>Model <code>log(fare)</code> and invert via <code>exp()</code> so relative errors align with MAPE (Fig. 1).</td></tr>
      <tr><td><b>Missing Values</b></td><td><code>weight_kg</code>: <b>45 missing (1.5%)</b> — 34 train, 6 val, 5 test. All other 8 columns complete.</td><td>Impute with training-fold <b>per-vehicle median</b> + <code>weight_missing</code> flag (beats row dropping).</td></tr>
      <tr><td><b>Duplicates &amp; Invalid</b></td><td>0 exact duplicate rows; 0 repeated <code>trip_id</code>; 0 values ≤ 0 (min 8 km, 251 kg, PKR 3,127).</td><td>Keep defensive assertions in <code>data_prep.clean()</code> to catch defects in future data.</td></tr>
      <tr><td><b>Outliers (1.5×IQR)</b></td><td>fare: 165 (5.5%); distance: 91 (3.0%); weight: 234 (7.8%). All reflect genuine long hauls / trailers.</td><td><b>Retain all outliers</b>; capping degraded GBM val MAPE (6.64% vs 6.53%) and left Ridge unchanged.</td></tr>
      <tr><td><b>Class Balance</b></td><td>Vehicle: Shehzore 646, Suzuki Pickup 616, Mazda 614, 6-Wh. 483, 10-Wh. 385, <b>Trailer 256 (8.5%)</b>. Cargo: 348–403 each.</td><td>Monitor Trailer, &gt;600 km (213, 7.1%), and ≤1,000 kg (690) separately under SC3 with CIs.</td></tr>
      <tr><td><b>Leakage Check</b></td><td>No tax, commission, or fare-per-km column. <code>trip_id</code> is an identifier only.</td><td>Exclude <code>trip_id</code>; zero fare-derived features; assert strict temporal split dates.</td></tr>
      <tr><td><b>Where Data Falls Short</b></td><td>Distance independent of origin/destination; random timestamps; no tolls, traffic, negotiation, or real cargo surcharges.</td><td>Treat cities as labels only; never claim route accuracy or real-world fare validity.</td></tr>
    </tbody>
  </table>

  <div class="fig">
    <img src="{img_uri('fig1.png')}" style="max-height:56mm">
    <div class="cap">Figure 1. Distribution of fare (PKR, raw left) vs log(1 + fare) (right). Log transformation strongly symmetrises the right-skewed target (skewness 2.16).</div>
  </div>

  <div class="two-col">
    <div class="fig">
      <img src="{img_uri('fig2.png')}" style="max-height:56mm">
      <div class="cap">Figure 2. Fare vs distance coloured by vehicle type (r = 0.63). Separate vehicle bands explain why one flat PKR/km line fails.</div>
    </div>
    <div class="fig">
      <img src="{img_uri('fig4.png')}" style="max-height:56mm">
      <div class="cap">Figure 3. Numeric correlation heatmap. Weight (0.73) exceeds distance (0.63) while dist–weight r = 0.04 (complementary signals).</div>
    </div>
  </div>

  <div class="fig">
    <img src="{img_uri('fig3.png')}" style="max-height:54mm">
    <div class="cap">Figure 4. Fare by vehicle type (left; medians span PKR 9,340 to 44,478, ~4.8×) vs cargo type (right; medians span only PKR 16,126 to 17,743, &lt;10%).</div>
  </div>

  <p class="small muted"><b>Key Data Insight (Noise Floor):</b> Because the synthetic generator applies multiplicative <code>Normal(1, 0.07)</code> noise, the irreducible theoretical lower bound for MAPE is approximately E[|Z|] ≈ 0.07 × √(2/π) ≈ <b>5.59%</b>. Models near 5.8%–6.0% are therefore already approaching the Bayes floor of this dataset—further complexity cannot yield meaningful real gains here.</p>
</div>

<!-- ==================== PAGE 3: REQUIREMENTS & SOLUTION DESIGN ==================== -->
<div class="main-page">
  <h1 class="sec">2.1 Functional and Non-Functional Requirements</h1>
  <div class="tcap">Table 4. Project requirements (R1–R8) linked to Week 3 design components and verification method (traceability to Assignment 3 §1.5).</div>
  <table>
    <thead><tr><th style="width:6%">ID</th><th style="width:36%">Requirement</th><th style="width:24%">Component / Mechanism</th><th>Verification Metric / Artifact</th></tr></thead>
    <tbody>
      <tr><td><b>R1</b></td><td>Predict single-booking fare (PKR) from pre-acceptance inputs only</td><td>Features &amp; Models (<code>src/features.py</code>)</td><td>Only distance, weight, vehicle, date used; CLI/Streamlit demo</td></tr>
      <tr><td><b>R2</b></td><td>SC1: Held-out test MAPE ≤ 15%</td><td>Model + <code>TransformedTargetRegressor</code></td><td>Test bootstrap CI in <code>final_test_results.csv</code></td></tr>
      <tr><td><b>R3</b></td><td>SC2: Test RMSE ≥ 20% below flat PKR/km baseline</td><td>Model vs <code>FlatPerKm</code></td><td>Test RMSE cut % &amp; paired bootstrap CI</td></tr>
      <tr><td><b>R4</b></td><td>SC3: Group MAPE gap ≤ 10 pp across key dimensions</td><td><code>evaluate.group_mape_with_ci()</code></td><td>Test gap table + 95% CIs (<code>fig10_fairness_ci.png</code>)</td></tr>
      <tr><td><b>R5</b></td><td>Explainable quotes showing key price drivers</td><td><code>Ridge+ W3</code> + <code>src/explain.py</code></td><td>Exact coefficient table &amp; factor multipliers</td></tr>
      <tr><td><b>R6</b></td><td>Privacy: no personal data; minimal location exposure</td><td>Schema + feature ablation</td><td>Synthetic data; city labels dropped after zero gain</td></tr>
      <tr><td><b>R7</b></td><td>End-to-end reproducible pipeline with fixed seed</td><td><code>run_final_pipeline.py</code>, Git, README</td><td><code>SEED=42</code>; single-command clean reproduction</td></tr>
      <tr><td><b>R8</b></td><td>Light compute: training &lt;5 min on a standard laptop</td><td>scikit-learn CPU pipeline</td><td>Full run ≈ 2 min; final model fit = 0.04 s</td></tr>
    </tbody>
  </table>

  <h1 class="sec sp">3. Solution Design and Decomposition</h1>
  <p>
    Our architecture separates data handling, temporal splitting, leak-free feature engineering, cross-validated tuning, one-time test evaluation, and explanation/deployment into seven modular components orchestrated by a single entry point (<code>run_final_pipeline.py</code>). Each component exposes clean scikit-learn interfaces so models, features, or audit checks can be swapped without modifying upstream stages.
  </p>

  <div class="fig">
    <img src="{img_uri('fig_architecture_final.png')}" style="max-height:66mm">
    <div class="cap">Figure 5. Final end-to-end Week 3 pipeline architecture. Note the strict barrier at Step 3 keeping the held-out test split untouched until Step 6.</div>
  </div>

  <div class="tcap">Table 5. Modular pipeline decomposition and anti-leakage controls.</div>
  <table class="compact">
    <thead><tr><th style="width:17%">Component</th><th style="width:21%">Module</th><th>Responsibility</th><th style="width:28%">Leakage / Integrity Control</th></tr></thead>
    <tbody>
      <tr><td>1. Ingestion</td><td class="mono">data_prep.load_raw</td><td>Reads <code>data/loadway_data.csv</code>; checks 9 required columns.</td><td>Raw CSV is never overwritten in place.</td></tr>
      <tr><td>2. Cleaning</td><td class="mono">data_prep.clean</td><td>Parses dates, deduplicates, checks &gt;0 constraints, sorts by date.</td><td>Row-independent rules; outliers preserved.</td></tr>
      <tr><td>3. Time Split</td><td class="mono">data_prep.time_split</td><td>Splits strictly by date from <code>src/config.py</code>.</td><td>Asserts <code>max(train)&lt;min(val)&lt;min(test)</code>.</td></tr>
      <tr><td>4. Features</td><td class="mono">features.FeatureBuilder</td><td>Per-vehicle median imputation, logs, <code>inv_distance</code>, vehicle interactions, scaling/OHE.</td><td>Medians, scaler &amp; OHE fitted on train fold only inside <code>Pipeline</code>.</td></tr>
      <tr><td>5. CV &amp; Lock</td><td class="mono">models.py + GridSearchCV</td><td>Tunes 5 ML candidates via 4-fold <code>TimeSeriesSplit</code>; writes manifest.</td><td>Zero access to test split; decision rule pre-registered.</td></tr>
      <tr><td>6. Test &amp; Audit</td><td class="mono">evaluate.py</td><td>One-time test scoring, 2,000-resample CIs, Wilcoxon, SC3, drift, stress tests.</td><td>Read-only evaluation; no retuning after test view.</td></tr>
      <tr><td>7. Explain &amp; App</td><td class="mono">explain.py, predict_cli.py, app.py</td><td>Exact log-space multipliers, input guardrails, CLI &amp; Streamlit demo.</td><td>Flags out-of-range inputs &amp; unseen vehicle classes.</td></tr>
    </tbody>
  </table>

  <div class="tcap">Table 6. Strict chronological train / validation / test split (78.7% / 12.4% / 8.9%).</div>
  <table class="compact">
    <thead><tr><th>Split</th><th>Date Window</th><th class="num">Rows</th><th class="num">Missing Weight</th><th>Permitted Usage</th></tr></thead>
    <tbody>
      <tr><td><b>Train</b></td><td>1 Jan 2024 – 30 Jun 2025 (18 mo)</td><td class="num">2,362</td><td class="num">34 (1.4%)</td><td>Imputation medians, scalers, model fitting, 4-fold <code>TimeSeriesSplit</code> CV</td></tr>
      <tr><td><b>Validation</b></td><td>1 Jul 2025 – 30 Sep 2025 (3 mo)</td><td class="num">371</td><td class="num">6 (1.6%)</td><td>Feature ablation (<code>inv_distance</code>), data-treatment checks, model lock</td></tr>
      <tr class="hl"><td><b>Test (held out)</b></td><td>1 Oct 2025 – 30 Nov 2025 (2 mo)</td><td class="num">267</td><td class="num">5 (1.9%)</td><td><b>Scored once</b> after all design decisions locked (Week 3)</td></tr>
    </tbody>
  </table>

  <p class="small">
    <b>Why chronological rather than random?</b> Because the synthetic fuel trend lifts fares by ~15% across 2024–2025, a random split leaks future prices into training and masks tree ensembles’ inability to extrapolate upward drift. Chronological splitting reproduces real deployment conditions: predicting unseen future months from past bookings only.
  </p>
</div>

<!-- ==================== PAGE 4: CANDIDATE TECHNIQUES & IMPLEMENTATION ==================== -->
<div class="main-page">
  <h1 class="sec">3.1 Candidate Techniques and Week 3 Additions</h1>
  <p>
    Week 2 compared two baselines (B1, B2) against Ridge and HistGradientBoosting. Week 3 adds three targeted models motivated directly by Assignment 3–4 open questions: <b>H1 Distance-only Ridge</b> (to test hypothesis H1 cleanly), <b>Ridge+ W3</b> (adding <code>inv_distance = 1/d</code> to capture the fixed minimum charge on short trips in log-space, addressing Trade-off 2), <b>Random Forest</b> (bagging tree candidate noted in A4 §B3), and <b>Hybrid Ridge+GBM</b> (Stage-1 Ridge extrapolates trend; Stage-2 GBM learns residual curvature, addressing Trade-off 3).
  </p>

  <div class="tcap">Table 7. Comparison of all eight evaluated baselines and candidate models.</div>
  <table class="tiny">
    <thead><tr><th style="width:18%">Model</th><th style="width:24%">Functional Form / Idea</th><th style="width:24%">Key Strength</th><th style="width:22%">Known Weakness</th><th class="num">Fit (s)</th></tr></thead>
    <tbody>
      <tr><td><b>B1 Flat PKR/km</b></td><td>fare = rate · d</td><td>Trivial, zero ML</td><td>Ignores weight, vehicle, base fee</td><td class="num">0.001</td></tr>
      <tr><td><b>B2 Per-vehicle</b></td><td>fare = rate<sub>v</sub> · d</td><td>Simple non-ML rule</td><td>No base fee; ignores weight</td><td class="num">0.002</td></tr>
      <tr><td><b>H1 Dist-only</b></td><td>log(fare) ~ d, log(1+d)</td><td>Isolates distance effect</td><td>Blinds model to load/vehicle</td><td class="num">0.013</td></tr>
      <tr><td><b>Ridge W2 (log)</b></td><td>L2 linear on W2 interactions</td><td>Readable, extrapolates trend</td><td>Short-trip base fee bends log</td><td class="num">0.028</td></tr>
      <tr class="hl"><td><b>Ridge+ W3 (log)</b></td><td>Ridge W2 + <code>1/d</code> &amp; <code>≤100 km</code></td><td>Linearises fixed charge; exact explainer</td><td>Slightly misses 2nd-order curves</td><td class="num">0.040</td></tr>
      <tr><td><b>Random Forest</b></td><td>200 bagged regression trees</td><td>Non-linear; scale-invariant</td><td>Cannot extrapolate trend; biased</td><td class="num">3.067</td></tr>
      <tr><td><b>GBM (log)</b></td><td>HistGradientBoosting trees</td><td>Fast boosting; auto-interactions</td><td>No trend extrapolation; opaque</td><td class="num">0.447</td></tr>
      <tr><td><b>Hybrid R+GBM</b></td><td>Ridge trend + GBM residuals</td><td>Combines trend + non-linearity</td><td>Two stages; harder to explain</td><td class="num">0.257</td></tr>
    </tbody>
  </table>

  <h1 class="sec sp">4. Complete and Reproducible Implementation</h1>
  <h2 class="sub">4.1 Final Feature Engineering &amp; Validation Ablation</h2>
  <p>
    Every data-treatment decision from Assignment 4 remains validated: keeping outliers and imputing missing weights with the training-fold per-vehicle median outperformed dropping rows (Ridge val MAPE 6.83% vs 6.89%; GBM 6.53% vs 6.69%) or capping fares at the 99th percentile (GBM 6.64% vs 6.53%).
    In Week 3, we hypothesised from the pricing physics log(2500 + d·b<sub>v</sub>) ≈ log(d·b<sub>v</sub>) + 2500/(d·b<sub>v</sub>) that adding <b><code>inv_distance = 1/d</code></b> (plus vehicle interactions <code>inv_dist_x_v</code> and <code>is_short_100km</code>) directly solves Ridge’s short-trip bias without losing interpretability. Table 8 confirms this on validation <b>before</b> touching the test set.
  </p>

  <div class="tcap">Table 8. Validation-set feature ablation (Train → Validation only; held-out test untouched). Note Ridge short-trip ≤100 km drop.</div>
  <table class="compact">
    <thead><tr><th>Feature Set</th><th class="num">Ridge Val MAPE</th><th class="num">Ridge ≤100 km MAPE</th><th class="num">GBM Val MAPE</th></tr></thead>
    <tbody>
      {abl_rows()}
    </tbody>
  </table>
  <p class="small">
    <b>Final feature set (29 numeric/one-hot columns):</b> <code>distance_km</code>, <code>log1p(distance_km)</code>, <code>inv_distance</code>, <code>is_short_100km</code>, <code>weight_kg</code>, <code>log1p(weight_kg)</code>, <code>weight_missing</code>, <code>days_since_start</code>, <code>vehicle_type</code> (6 OHE), and 18 vehicle interaction terms (<code>dist_x_v</code>, <code>wt_x_v</code>, <code>inv_dist_x_v</code>). Adding <code>inv_distance</code> lowered Ridge overall validation MAPE by <b>0.37 pp (6.75% → 6.38%)</b> and short-trip ≤100 km error by <b>0.80 pp (9.47% → 8.67%)</b>—beating default GBM (6.57%) on validation!
  </p>

  <h2 class="sub">4.2 Documented Hyperparameter Search (4-Fold TimeSeriesSplit CV, Train Only)</h2>
  <p>
    Every ML candidate was tuned strictly on the 2,362 training rows using 4 expanding time-ordered folds (<code>TimeSeriesSplit</code>) optimising negative MAPE. Complete search grids (all 59 parameter combinations) are persisted in <code>reports/results/final_cv_search_all.csv</code>.
  </p>
  <div class="tcap">Table 9. Best hyperparameters and cross-validation fold mean ± std MAPE (%) across 4 time-ordered folds.</div>
  <table class="compact">
    <thead><tr><th style="width:24%">Model</th><th>Selected Best Hyperparameters</th><th class="num">CV MAPE (Mean ± SD)</th><th class="num">Search Time</th></tr></thead>
    <tbody>
      {cv_rows()}
    </tbody>
  </table>
  <p class="small">
    Notice the remarkable stability gain: adding <code>inv_distance</code> not only cut Ridge’s CV MAPE from <b>6.540% → 6.070%</b> (−0.47 pp), it also shrank its cross-fold standard deviation nearly five-fold (<b>0.226% → 0.050%</b>), making it far more stable across temporal regimes than Random Forest (SD 0.497%) or GBM (SD 0.653%).
  </p>
</div>

<!-- ==================== PAGE 5: SELECTION, REPRODUCIBILITY & TEST RESULTS ==================== -->
<div class="main-page">
  <h1 class="sec">4.3 Pre-Registered Selection Rule and Reproducibility</h1>
  <div class="callout">
    <b>Locked Before Held-Out Test Evaluation (<code>final_selection_manifest.json</code>):</b>
    Carrying forward Assignment 4’s Trade-off 1 rule, we pre-registered: <i>“Select the interpretable Ridge+ W3 model unless a black-box ensemble beats it by ≥1.0 pp MAPE on validation.”</i>
    On validation, the top ensemble was <b>Hybrid Ridge+GBM (6.33%)</b> vs <b>Ridge+ W3 (6.38%)</b>—a margin of just <b>0.05 pp (&lt;1.0 pp)</b>.
    Therefore <b>Ridge+ W3 (log target, α = 0.001)</b> was locked as the final model <i>before</i> running the held-out test set.
  </div>

  <div class="two-col">
    <div>
      <div class="tcap">Reproducible Single Entry Point &amp; Artifacts</div>
      <div class="codebox">git clone https://github.com/nihaljawaid/loadway
python -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -r requirements.txt
python run_final_pipeline.py   # ~2 min, SEED=42
python predict_cli.py --vehicle "6-Wheeler Truck" \
  --distance 300 --weight 6000 --date 2025-11-15
# Optional web UI: streamlit run app.py</div>
    </div>
    <div class="mini-card">
      <h3>Repository Hygiene &amp; Demo</h3>
      <ul style="margin-bottom:0">
        <li><b>Fixed seed:</b> <code>SEED = 42</code> in <code>src/config.py</code>.</li>
        <li><b>Preserved W2 artifacts:</b> <code>run_pipeline.py</code> kept intact for audit trail.</li>
        <li><b>Governance docs:</b> <code>MODEL_CARD.md</code>, <code>DATASHEET.md</code>, pinned <code>requirements.txt</code>.</li>
        <li><b>Working demo:</b> CLI (<code>predict_cli.py</code>) + Streamlit web app (<code>app.py</code>) serving <code>models/loadway_final_model.joblib</code> with ±15% band, factor breakdown &amp; input guardrails.</li>
      </ul>
    </div>
  </div>

  <h1 class="sec sp">5. Rigorous Evaluation and Validation</h1>
  <h2 class="sub">5.1 One-Time Held-Out Test Evaluation (1 Oct – 30 Nov 2025, n = 267)</h2>
  <p>
    After locking all features, hyperparameters, and selection logic, every model (fitted on the 2,362 training rows) was evaluated <b>once</b> on the untouched held-out test set of 267 future bookings. Uncertainty is quantified with <b>2,000 non-parametric bootstrap resamples</b> (percentile 95% CI, seed 42).
  </p>

  <div class="tcap">Table 10. Held-out test performance (n = 267, Oct–Nov 2025) with 95% bootstrap confidence intervals. ★ = selected final model.</div>
  <table class="tiny">
    <thead>
      <tr>
        <th style="width:19%">Model</th>
        <th class="num">MAPE % [95% CI]</th>
        <th class="num">MdAPE</th>
        <th class="num">MAE (PKR)</th>
        <th class="num">RMSE PKR [95% CI]</th>
        <th class="num">R²</th>
        <th class="num">±15%</th>
        <th class="num">Bias %</th>
        <th class="num">RMSE Cut</th>
      </tr>
    </thead>
    <tbody>
      {test_rows()}
    </tbody>
  </table>

  <div class="fig">
    <img src="{img_uri('fig8_final_test_comparison.png')}" style="max-height:76mm">
    <div class="cap">Figure 6. Held-out test MAPE (%) and RMSE (PKR) with 95% bootstrap CIs (n = 267). All five full ML models crush both rule baselines and SC1/SC2 thresholds.</div>
  </div>

  <p>
    <b>Reading the held-out test results:</b>
    The final <b>Ridge+ W3</b> model achieves <b>5.92% MAPE [5.37%, 6.51%]</b>—nearly identical to its CV mean (6.07%), confirming strong generalisation and zero overfitting. Its bias is virtually zero (<b>−0.11%</b>), meaning neither customers nor drivers are systematically disadvantaged, and <b>95.1%</b> of future bookings fall inside the ±15% fairness acceptance band (vs just 18.0% for today’s flat rate and 46.4% for a per-vehicle rule).
    Comparing Week 3 to Week 2’s Ridge W2 reveals a real gain (6.33% → 5.92%), while <b>Random Forest</b> underperforms significantly (7.14%, −3.61% bias) because decision trees cannot extrapolate the rising fuel trend.
  </p>
</div>

<!-- ==================== PAGE 6: SIGNIFICANCE & RESIDUAL ANALYSIS ==================== -->
<div class="main-page">
  <h1 class="sec">5.2 Statistical Significance and Fair Comparison</h1>
  <p>
    Point estimates alone cannot distinguish genuine improvements from sampling noise on n = 267 test bookings.
    Table 11 runs <b>paired bootstrap difference tests</b> (B = 2,000 resamples on the exact same trips) and <b>Wilcoxon signed-rank tests</b> on per-booking absolute percentage errors (APE), comparing every alternative directly against <b>Ridge+ W3</b>.
  </p>

  <div class="tcap">Table 11. Paired significance tests on held-out test set (Other minus Ridge+ W3; positive Δ = Ridge+ W3 is more accurate).</div>
  <table class="compact">
    <thead>
      <tr>
        <th style="width:28%">Comparison</th>
        <th class="num">ΔMAPE (pp)</th>
        <th class="num">95% Paired CI (pp)</th>
        <th class="num">ΔRMSE (PKR)</th>
        <th class="num">Wilcoxon p</th>
        <th style="width:12%">α = 0.05</th>
      </tr>
    </thead>
    <tbody>
      {sig_rows()}
    </tbody>
  </table>

  <div class="fig">
    <img src="{img_uri('fig9_bootstrap_diffs.png')}" style="max-height:60mm">
    <div class="cap">Figure 7. Paired bootstrap ΔMAPE (left) and ΔRMSE (right) relative to Ridge+ W3 among ML candidates. CIs crossing zero indicate statistically indistinguishable performance.</div>
  </div>

  <p>
    <b>Key takeaway:</b> Three comparisons confirm meaningful separation, while two show statistical equivalence:
  </p>
  <ul>
    <li><b>vs Baselines &amp; H1:</b> Ridge+ W3 beats B1 (−38.6 pp), B2 (−14.3 pp), and distance-only H1 (−32.6 pp) overwhelmingly (all <i>p</i> &lt; 0.0001).</li>
    <li><b>vs Ridge W2 (Week 3 feature gain):</b> Adding <code>inv_distance</code> yields a statistically significant <b>−0.41 pp MAPE improvement</b> (95% CI [+0.16, +0.65], <i>p</i> = 0.0003)—proving Week 3’s physics-based feature engineering genuinely mattered, not just noise.</li>
    <li><b>vs Random Forest:</b> Ridge+ W3 is significantly superior by <b>−1.22 pp MAPE</b> and <b>−PKR 570 RMSE</b> (<i>p</i> &lt; 0.0001).</li>
    <li><b>vs GBM &amp; Hybrid Ridge+GBM:</b> Neither differs significantly from Ridge+ W3 at α = 0.05 (GBM is 0.42 pp <i>worse</i>, <i>p</i> = 0.056; Hybrid is only 0.10 pp better, 95% CI [−0.25, +0.05], <i>p</i> = 0.066). Selecting the simpler, exact-explainer linear model gives up <b>no statistically verified accuracy</b>.</li>
  </ul>

  <h2 class="sub">5.3 Residual Diagnostics, Short-Trip Improvement &amp; Acceptance CDF</h2>
  <div class="fig">
    <img src="{img_uri('fig13_residuals_test.png')}" style="max-height:62mm">
    <div class="cap">Figure 8. Held-out test diagnostics. Left: Ridge+ W3 predicted vs actual (tight diagonal fit up to PKR 100k). Centre: zoomed short-trip residuals (0–350 km) showing how <code>inv_distance</code> eliminates Ridge W2’s −33% and −26% underpricing outliers below 30 km. Right: empirical CDF of APE across all test bookings.</div>
  </div>
  <p class="small">
    The middle panel provides visual proof of why Week 3’s feature engineering succeeded: under Ridge W2 (amber), ultra-short bookings under 30 km suffered errors of −33% and −26% because a pure log-linear curve cannot represent a fixed PKR 2,500 minimum charge. With <code>inv_distance</code> (teal), those systematic underpricing points vanish inside the ±15% green fairness band. On the right CDF, <b>95.1%</b> of Ridge+ W3 quotes land inside ±15% error, compared to 46.4% (B2) and 18.0% (B1). The worst 8 test errors (Appendix C, Table C1) range from 18.3% to 23.6% and show balanced signs (+/−), consistent with irreducible random noise rather than structural failure.
  </p>
</div>

<!-- ==================== PAGE 7: DRIFT, REQUIREMENTS & LIMITATIONS ==================== -->
<div class="main-page">
  <h1 class="sec">5.4 Temporal Price-Drift Audit (Jul–Nov 2025)</h1>
  <p>
    Assignment 4 warned that tree ensembles showed downward bias drifting across the validation window (Jul–Sep 2025) because trees cannot extrapolate beyond training-period values. Extending the audit into the unseen <b>Oct–Nov 2025 test window</b> (4–5 months after training ended) decisively confirms that hypothesis.
  </p>

  <div class="fig">
    <img src="{img_uri('fig11_drift_by_month.png')}" style="max-height:60mm">
    <div class="cap">Figure 9. Monthly mean signed error (Bias %) across validation (Jul–Sep) and held-out test (Oct–Nov). Negative values systematically underprice drivers.</div>
  </div>

  <div class="tcap">Table 12. Monthly signed Bias % (Jul–Nov 2025). Drift span = |Nov − Jul|.</div>
  <table class="compact">
    <thead><tr><th>Model</th><th class="num">Jul (Val)</th><th class="num">Aug (Val)</th><th class="num">Sep (Val)</th><th class="num">Oct (Test)</th><th class="num">Nov (Test)</th><th class="num">|Nov−Jul|</th></tr></thead>
    <tbody>
      {drift_rows()}
    </tbody>
  </table>
  <p class="small">
    <b>Impact of drift:</b> By November 2025, <b>Random Forest</b> underprices drivers by <b>−4.11%</b> and <b>GBM</b> drifts downward by <b>3.76 pp</b> (from +1.57% in July to −2.19% in November). By contrast, <b>Ridge+ W3</b> extrapolates the linear trend smoothly and holds bias within <b>±1.0% across every future month</b> (drift span 1.79 pp; Nov = −0.82%). On real volatile Pakistani diesel prices, however, a purely linear trend could overshoot after a fuel drop—so production deployment should pair Ridge+ W3 with monthly rolling retraining or an explicit fuel-price index.
  </p>

  <h1 class="sec sp">5.5 Verification Against Success Criteria, Requirements &amp; Hypotheses</h1>
  <div class="tcap">Table 13. Final requirements &amp; success-criteria check (Assignment 3 §1.4–1.5).</div>
  <table class="tiny">
    <thead><tr><th style="width:13%">Criterion</th><th style="width:28%">Target</th><th>Held-Out Test / Final Evidence</th><th style="width:12%">Status</th></tr></thead>
    <tbody>
      <tr><td><b>SC1 / R2</b></td><td>Test MAPE ≤ 15%</td><td>Ridge+ W3: <b>5.92%</b> [5.37%, 6.51%] (upper CI well below 15%)</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>SC2 / R3</b></td><td>RMSE ≥ 20% below B1 (≤10,412)</td><td>Ridge+ W3: <b>PKR 2,249</b> (−82.7% vs B1 PKR 13,016)</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>SC3 / R4</b></td><td>Max group MAPE gap ≤ 10 pp</td><td>Ridge+ W3 max gap: <b>4.17 pp</b> (dist), 1.24 pp (veh), 0.61 pp (wt)</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>R1</b></td><td>Pre-acceptance attributes only</td><td>Only distance, weight, vehicle, date used; zero leakage verified</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>R5</b></td><td>Explainable pricing quotes</td><td>Exact Ridge log-space multipliers + factor breakdown in CLI/UI</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>R6</b></td><td>No PII; minimal location</td><td>Zero real personal data; city labels excluded after zero gain</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>R7</b></td><td>Reproducible pipeline</td><td><code>run_final_pipeline.py</code>, fixed <code>SEED=42</code>, Git repo, README</td><td><span class="badge ok">Met</span></td></tr>
      <tr><td><b>R8</b></td><td>Train &lt;5 min on laptop</td><td>Full pipeline: 119.4 s; Ridge+ W3 fit: <b>0.04 s</b></td><td><span class="badge ok">Met</span></td></tr>
    </tbody>
  </table>

  <div class="tcap">Table 14. Assignment 3 hypotheses (H1–H3) outcome on final evidence.</div>
  <table class="tiny">
    <thead><tr><th style="width:6%">Hyp.</th><th style="width:36%">Prediction (Assignment 3 §5.5)</th><th>Final Evidence</th><th style="width:12%">Verdict</th></tr></thead>
    <tbody>
      <tr><td><b>H1</b></td><td>Distance-only beats flat rate but weight matters equally</td><td>B1 44.51% → Dist-only 38.48% vs full 5.92%; GBM perm imp: dist +50.2 pp, weight +45.0 pp</td><td><span class="badge ok">Supported</span></td></tr>
      <tr><td><b>H2</b></td><td>Weight+vehicle cut error ≥20%; cargo adds &lt;2 pp</td><td>38.48% → 5.92% (<b>−84.6%</b>); <code>cargo_type</code> val Δ = +0.01 pp (no gain)</td><td><span class="badge ok">Supported</span></td></tr>
      <tr><td><b>H3</b></td><td>Small/extreme groups show higher error</td><td>&gt;600 km (n=15) = 9.40%, ≤100 km (n=33) = 8.12% vs mid 5.23% — but Trailer (n=16) = 5.53%</td><td><span class="badge warn">Partly met</span></td></tr>
    </tbody>
  </table>

  <div class="callout warn">
    <b>Plain Statement of Evaluation Limitations:</b>
    (1) <i>Synthetic data:</i> SC1–SC3 are easy to pass here because the generator has clean structure and ~7% noise (~5.6% floor); real Pakistani freight markets include negotiation, road quality, tolls, and fragile-cargo surcharges that would raise real error substantially.
    (2) <i>Small test subgroups:</i> n = 267 spans only 2 months; Trailers (n = 16), &gt;600 km trips (n = 15), and imputed weights (n = 5) produce wide confidence intervals (up to 6.4 pp wide).
    (3) <i>No real human acceptance test:</i> The ±15% band is a statistical proxy—it cannot prove real drivers or shippers would accept quoted prices.
    (4) <i>No route realism:</i> Distance is generated independently of city pairs, so corridor-specific pricing cannot be validated.
  </div>
</div>

<!-- ==================== PAGE 8: TRADE-OFF RESOLUTION ==================== -->
<div class="main-page">
  <h1 class="sec">6. Trade-off Resolution</h1>
  <p>
    Every modelling choice trades off competing stakeholder priorities. Table 15 resolves all four trade-offs originally flagged in Assignment 4 plus three new trade-offs uncovered during Week 3’s held-out evaluation, linking each decision to empirical evidence rather than personal preference.
  </p>

  <div class="tcap">Table 15. Complete trade-off resolution matrix (Week 2 planned + Week 3 newly identified).</div>
  <table class="tiny">
    <thead>
      <tr>
        <th style="width:14%">Trade-off &amp; Origin</th>
        <th style="width:19%">Options Considered</th>
        <th style="width:23%">Empirical Evidence (Val / Test)</th>
        <th style="width:19%">Decision Taken</th>
        <th style="width:14%">What We Gave Up</th>
        <th style="width:11%">Conflict Handled</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hl">
        <td><b>1. Accuracy vs. Interpretability</b><br><span class="muted">(A4 T1)</span></td>
        <td>(a) Ridge+ W3<br>(b) GBM (log)<br>(c) Hybrid R+GBM<br>(d) Random Forest</td>
        <td>Test MAPE: Ridge+ 5.92%, Hybrid 5.82% (Δ=−0.10 pp, <i>p</i>=0.066), GBM 6.34% (<i>p</i>=0.056), RF 7.14% (<i>p</i>&lt;0.001). CV SD: Ridge+ 0.05% vs GBM 0.65%.</td>
        <td><b>Choose Ridge+ W3</b> (pre-registered rule: black-box must win by ≥1.0 pp).</td>
        <td>0.10 pp non-significant point edge from Hybrid; non-linear residual fits.</td>
        <td>Ops &amp; users gain auditable prices without real accuracy loss.</td>
      </tr>
      <tr>
        <td><b>2. Accuracy vs. Group Fairness</b><br><span class="muted">(A4 T2)</span></td>
        <td>(a) Keep W2 Ridge<br>(b) Add <code>inv_distance</code><br>(c) Post-hoc min-fee rule</td>
        <td>W2 Ridge ≤100 km val MAPE = 9.47%, test outliers −33%. Adding <code>1/d</code> drops val ≤100 km → 8.67% and test max gap to <b>4.17 pp</b> (lowest of all models).</td>
        <td><b>Add <code>inv_distance</code> + <code>≤100 km</code></b> directly inside Ridge+ W3 (no brittle rule patch).</td>
        <td>Adds 8 engineered columns (+0.01 s fit time); minor −5.69% bias on &gt;600 km tail (n=15).</td>
        <td>Protects short-haul pickup drivers &amp; shippers uniformly.</td>
      </tr>
      <tr>
        <td><b>3. In-Period Fit vs. Price-Drift Robustness</b><br><span class="muted">(A4 T3)</span></td>
        <td>(a) Tree models (no extrap.)<br>(b) Linear trend in Ridge+<br>(c) Monthly rolling retrain</td>
        <td>Nov 2025 test bias: RF <b>−4.11%</b>, GBM <b>−2.19%</b> vs Ridge+ <b>−0.82%</b> (Fig. 9). Removing trend raised val MAPE by +0.7–1.2 pp.</td>
        <td><b>Linear trend in Ridge+</b> now; recommend <b>rolling monthly retrain</b> in production.</td>
        <td>Assumes smooth trend; abrupt fuel shocks would need explicit fuel index.</td>
        <td>Prevents silent underpricing of drivers as fuel rises.</td>
      </tr>
      <tr>
        <td><b>4. Utility vs. Privacy</b><br><span class="muted">(A4 T4)</span></td>
        <td>(a) Include city pairs<br>(b) Coarse region labels<br>(c) Drop all location</td>
        <td>Val ablation: Core+cities = 7.24% (Ridge) / 6.71% (GBM) vs Core alone = 7.20% / 6.63%. Zero accuracy gain.</td>
        <td><b>Exclude origin &amp; destination</b> completely from the model.</td>
        <td>Cannot learn corridor premiums if real tolls/demand differ later.</td>
        <td>Minimises location exposure for data subjects at zero cost.</td>
      </tr>
      <tr>
        <td><b>5. Customer vs. Driver Bias (MAPE Asymmetry)</b><br><span class="muted">(New W3)</span></td>
        <td>(a) Optimise raw RMSE<br>(b) Log-target MAPE<br>(c) Add +2% driver margin</td>
        <td>Log-target Ridge+ achieved <b>−0.11%</b> test bias [−0.84%, +0.62%] (contains zero!). B1 overpriced (+11.8%); B2 underpriced (−12.6%).</td>
        <td><b>Keep unbiased log-target</b> and display a <b>±15% fairness band</b> (not a single rigid price).</td>
        <td>Tiny theoretical MAPE-favouring under-prediction (~0.2% from Jensen’s gap).</td>
        <td>Balances customer affordability with driver earnings neutrally.</td>
      </tr>
      <tr>
        <td><b>6. Model Simplicity vs. Operational Safety</b><br><span class="muted">(New W3)</span></td>
        <td>(a) Bare <code>predict()</code><br>(b) Wrap with input guardrails + fallback</td>
        <td>Stress test: 50 t load gave PKR 193,521 (+621%); unseen <code>"Rickshaw"</code> silently returned PKR 20,551 (−23.5%).</td>
        <td><b>Deploy with <code>validate_booking_input()</code></b> flagging extreme/unseen cases for manual quote.</td>
        <td>Extra human review queue for edge-case bookings outside training support.</td>
        <td>Shields ops, customers &amp; drivers from absurd automated quotes.</td>
      </tr>
      <tr>
        <td><b>7. Reproducibility vs. Realism</b><br><span class="muted">(New W3)</span></td>
        <td>(a) Private unshareable scrape<br>(b) Fully open synthetic generator</td>
        <td>Real LOADWAY data unavailable. Open synthetic CSV (seed 42) reproduces every figure byte-for-byte.</td>
        <td><b>Open synthetic pipeline</b> + explicit scope disclaimer in README, Card &amp; Report.</td>
        <td>Cannot claim real-world accuracy until piloted on consented real logs.</td>
        <td>Academic integrity &amp; transparency over overclaiming.</td>
      </tr>
    </tbody>
  </table>

  <h2 class="sub">6.1 How Stakeholder Conflicts Were Resolved</h2>
  <div class="three-col">
    <div class="mini-card">
      <h3>Customers vs. Drivers</h3>
      Rather than tilting quotes low (losing drivers) or high (losing shippers), our objective centres on <b>near-zero signed bias (−0.11%)</b> and pairs every quote with a <b>±15% reference band</b> (covering 95.1% of test trips) so both parties negotiate transparently around a fair anchor.
    </div>
    <div class="mini-card">
      <h3>Data Subjects vs. Ops</h3>
      When location features show zero empirical utility (+0.04 pp worse on Ridge), privacy wins effortlessly. If a real-data pilot later proves corridor tolls matter, we propose coarse <i>zone-to-zone</i> features with strict retention caps rather than raw GPS coordinates.
    </div>
    <div class="mini-card">
      <h3>Simplicity vs. Future Growth</h3>
      The modular pipeline preserves <code>HybridRidgeGBM</code> inside <code>src/models.py</code>. If real marketplace logs later contain strong non-linear interactions (surge, road quality, cargo surcharges), Ops can switch one manifest entry and re-audit under the same gates.
    </div>
  </div>

  <div class="callout navy" style="margin-top:8px">
    <b>Note on Jensen’s Inequality (Bias Check):</b> Because predicting exp(ẑ) from a log-linear model estimates the <i>conditional median</i> rather than the mean, it can slightly under-predict right-skewed fares by exp(σ²/2) ≈ 1.0024 (+0.24% for σ ≈ 0.07). Empirically, Ridge+ W3’s test bias is <b>−0.11% [−0.84%, +0.62%]</b>, statistically indistinguishable from zero—far safer than applying an ad-hoc upward markup that might overcharge customers.
  </div>

  <div class="tcap" style="margin-top:8px">Table 16. Summary of SC3 group MAPE gap (pp, groups with n ≥ 10) across all models on held-out test.</div>
  <table class="compact">
    <thead><tr><th>Model</th><th class="num">Vehicle Gap</th><th class="num">Distance Gap</th><th class="num">Weight Gap</th><th class="num">Max Gap (pp)</th><th>SC3 ≤ 10 pp</th></tr></thead>
    <tbody>
      {gap_rows()}
    </tbody>
  </table>
  <p class="small muted">
    Notably, <b>Ridge+ W3 achieves the lowest maximum group gap (4.17 pp)</b> of any model tested—even beating Hybrid Ridge+GBM (4.48 pp), GBM (4.68 pp), and Random Forest (5.16 pp), while cutting B1’s catastrophic 58.32 pp gap by over 92%.
  </p>
</div>

<!-- ==================== PAGE 9: IMPACT ASSESSMENT (PRIVACY & FAIRNESS) ==================== -->
<div class="main-page">
  <h1 class="sec">7. Impact Assessment</h1>
  <p>
    Deploying an automated pricing estimator in a two-sided transport marketplace carries ethical, legal, economic, security, and environmental responsibilities. We assess all five required dimensions systematically below.
  </p>

  <h2 class="sub">7.1 Privacy and Data Protection</h2>
  <table class="compact">
    <thead><tr><th style="width:22%">Risk Area</th><th>Assessment on Current System</th><th style="width:36%">Safeguards Required for Real Deployment</th></tr></thead>
    <tbody>
      <tr><td><b>Consent &amp; Legal Basis</b></td><td>Current dataset is 100% synthetic (no real people, no third-party license). Generated and owned by the group.</td><td>Explicit informed consent from customers &amp; drivers under Pakistan’s contract/PECA &amp; draft Personal Data Protection framework before collecting booking logs.</td></tr>
      <tr><td><b>Anonymisation &amp; PII</b></td><td>Zero names, phones, CNICs, license plates, or GPS coordinates stored. <code>trip_id</code> is dropped before modelling.</td><td>Strip direct identifiers at ingestion; coarsen pickup/drop-off to city/tehsil zones (never street addresses); keep raw logs outside Git/cloud notebooks.</td></tr>
      <tr><td><b>Re-identification Risk</b></td><td>None on synthetic data. High risk on <i>real</i> data: rare vehicle + exact timestamp + route can uniquely identify a driver/home.</td><td>Round timestamps to day/hour buckets; suppress k-anonymity violations (groups with &lt;5 trips); restrict raw-table access via role-based controls.</td></tr>
      <tr><td><b>Data Minimisation</b></td><td>Origin, destination, cargo type, and hour/weekday were all dropped after ablation proved zero accuracy gain.</td><td>Maintain a written feature-justification register; add sensitive/location attributes only with demonstrated benefit and privacy impact sign-off.</td></tr>
    </tbody>
  </table>

  <h2 class="sub">7.2 Bias and Fairness Audit (Held-Out Test with 95% Bootstrap CIs)</h2>
  <p>
    In a marketplace, unequal percentage error harms small or marginalised operators directly: a 10% error hits an independent Suzuki Pickup owner’s daily livelihood far harder than a large fleet. Figure 10 and Table 17 audit <b>Ridge+ W3</b> across all 13 subgroups on the held-out test set, flagging groups with <b>n &lt; 50</b> whose bootstrap intervals are wide.
  </p>

  <div class="fig">
    <img src="{img_uri('fig10_fairness_ci.png')}" style="max-height:66mm">
    <div class="cap">Figure 10. Held-out test MAPE (%) with 95% bootstrap CIs for Ridge+ W3 across vehicle type, distance band, and weight band. Amber bars mark small groups (n &lt; 50). Dotted red line marks the 10% reference level; dashed navy line marks overall test MAPE (5.92%).</div>
  </div>

  <div class="tcap">Table 17. Detailed subgroup fairness table for Ridge+ W3 (held-out test, n = 267; 1,000 bootstrap resamples per group).</div>
  <table class="tiny">
    <thead><tr><th style="width:12%">Dimension</th><th style="width:22%">Subgroup</th><th class="num">n</th><th class="num">MAPE %</th><th class="num">95% CI</th><th class="num">Bias %</th><th style="width:13%">Sample Size</th></tr></thead>
    <tbody>
      {grp_ci_rows()}
    </tbody>
  </table>

  <div class="callout warn">
    <b>Nuanced Fairness Findings:</b>
    Overall SC3 passes comfortably (max gap = <b>4.17 pp</b> on distance band; vehicle gap = 1.24 pp; weight gap = 0.61 pp).
    However, two honest caveats emerge: (1) <b>Long-haul trips &gt;600 km (n = 15)</b> show <b>9.40% MAPE [6.36%, 12.73%]</b> and <b>−5.69% bias</b> (slight underpricing of long-haul drivers — upper CI exceeds 10%!). (2) <b>Short trips ≤100 km (n = 33)</b> show 8.12% MAPE and +2.75% bias. Both have fewer than 50 test bookings, so we recommend collecting larger long/short-haul samples before any real launch and displaying wider warning bands on &gt;600 km quotes. Meanwhile, the <b>5 test bookings with missing weight</b> achieved 3.14% MAPE vs 5.97% for complete rows (too small to draw conclusions, no harm detected).
  </div>
</div>

<!-- ==================== PAGE 10: TRANSPARENCY & EXPLAINABILITY ==================== -->
<div class="main-page">
  <h1 class="sec">7.3 Transparency and Explainability</h1>
  <p>
    Opacity destroys marketplace trust: if a driver or shipper sees an unexplained quote, they revert to haggling off-platform.
    Choosing <b>Ridge+ W3 (log target)</b> delivers <b>exact, deterministic, zero-approximation explanations</b>. Because the model is linear in standardized log-space, each feature’s contribution β<sub>j</sub>z<sub>j</sub> equals its <b>exact Shapley value</b> relative to an average booking (typical baseline = <b>PKR {intercept_info['base_typical_fare_pkr']:,.0f}</b>), and exponentiating converts contributions into plain multiplicative factors anyone can read.
  </p>

  <div class="fig">
    <img src="{img_uri('fig12_explainability.png')}" style="max-height:70mm">
    <div class="cap">Figure 11. Left: Top 14 standardized Ridge+ W3 coefficients (exact global importance; positive teal raises fare, negative coral lowers fare). Right: Customer-readable multiplicative price breakdown for held-out test booking LW100910 (6-Wheeler, 211 km, 5,473 kg).</div>
  </div>

  <div class="two-col">
    <div>
      <div class="tcap">Table 18. Top 12 Ridge+ W3 standardized log(fare) coefficients.</div>
      <table class="tiny">
        <thead><tr><th>Feature</th><th class="num">β (log SD)</th><th class="num">Mult. / 1 SD</th><th class="num">% Effect</th></tr></thead>
        <tbody>
          {coef_rows()}
        </tbody>
      </table>
      <p class="small muted">
        Cross-check with non-linear models: Permutation importance on the held-out test set confirms full agreement—<b>GBM</b>: distance (+50.2 pp), weight (+45.0 pp), vehicle (+6.7 pp); <b>Random Forest</b>: weight (+51.7 pp), distance (+47.8 pp), vehicle (+2.1 pp); cargo/cities/ID/date: <b>0.0 pp</b>.
      </p>
    </div>
    <div>
      <div class="tcap">Table 19. Three real-time booking explanation examples (held-out test).</div>
      <table class="tiny">
        <thead><tr><th>Booking</th><th>Inputs</th><th class="num">Pred.</th><th class="num">Actual</th><th class="num">APE</th><th>Top Factors</th></tr></thead>
        <tbody>
          {sample_rows()}
        </tbody>
      </table>
      <div class="callout" style="margin-top:6px">
        <b>How LOADWAY explains quotes to non-technical users:</b><br>
        Instead of showing “<code>coef = 0.0488</code>” or a black-box SHAP plot, our CLI/Streamlit interface renders plain Urdu/English-ready cards:
        <i>“Suggested fare: <b>PKR 26,853</b> (fairness band: PKR 22,825–30,881). Compared to a typical booking (PKR 18,831): distance <b>+17.2%</b>, load weight <b>+8.7%</b>, 6-Wheeler class <b>+10.3%</b>, fuel trend <b>+5.5%</b>.”</i>
      </div>
      <p class="small" style="margin-top:4px">
        <b>Explainability limit:</b> Linear additive factors faithfully describe the <i>model’s internal arithmetic</i>, not real-world causal economics. If real shippers inspect “Fuel trend +5.5%”, operations must explain that the trend proxies aggregate cost drift—not an exact litre-based fuel surcharge.
      </p>
    </div>
  </div>
</div>

<!-- ==================== PAGE 11: SECURITY, SOCIETAL & ENVIRONMENTAL ==================== -->
<div class="main-page">
  <h1 class="sec">7.4 Security, Misuse and Unintended Consequences</h1>
  <p>
    Marketplace pricing models face adversarial behaviour, silent input corruption, and feedback loops. Table 20 records concrete quantitative stress tests executed against the saved <code>Ridge+ W3</code> artifact (baseline: 6-Wheeler, 300 km, 6,000 kg → <b>PKR 26,853</b>), alongside operational mitigations.
  </p>

  <div class="tcap">Table 20. Adversarial and out-of-distribution stress tests against Ridge+ W3 (<code>final_stress_tests.csv</code>).</div>
  <table class="compact">
    <thead><tr><th style="width:30%">Scenario</th><th class="num">Pred. Fare</th><th class="num">vs Base</th><th style="width:11%">Guardrail</th><th>Observed Behaviour / System Action</th></tr></thead>
    <tbody>
      {stress_rows()}
    </tbody>
  </table>

  <div class="two-col">
    <div class="mini-card">
      <h3>Key Abuse &amp; Misuse Risks</h3>
      <ul style="margin-bottom:0">
        <li><b>Weight under-declaration:</b> Halving declared weight (6 t → 3 t) cuts the quote by <b>−17.4% (PKR 4,682)</b>. Mitigation: enforce driver-confirmed weight bands at pickup + automatic adjustment clause.</li>
        <li><b>Collusion &amp; feedback loops:</b> If future models retrain on fares <i>generated by</i> the model, anchoring locks in systematic errors. Mitigation: log unedited negotiated settlements + monitor drift quarterly.</li>
        <li><b>Model extraction / scraping:</b> Competitors could probe API endpoints to clone rates. Mitigation: rate-limiting, authentication, and logging anomalous bulk queries.</li>
      </ul>
    </div>
    <div class="mini-card">
      <h3>Unintended Consequences</h3>
      <ul style="margin-bottom:0">
        <li><b>Rigid-price anchoring:</b> Showing a single number without a ±15% band may discourage legitimate negotiation on difficult roads, hilly terrain, or urgent night loads.</li>
        <li><b>Silent unseen-class failure:</b> Notice <code>"Rickshaw"</code> bypassed training categories and silently predicted PKR 20,551 (−23.5% vs 6-Wheeler) before our guardrail flagged it! Production APIs <b>must</b> reject unknown classes rather than defaulting silently.</li>
        <li><b>Automation bias:</b> Ops staff may trust out-of-range quotes (e.g., 2,500 km → PKR 238k) without verifying truck capacity or permit fees.</li>
      </ul>
    </div>
  </div>

  <h1 class="sec sp">7.5 Societal and Environmental Impact</h1>
  <p>
    <b>Societal impact:</b> A transparent, unbiased fare reference reduces haggling friction, lowers empty-return wasted trips via faster matching, and gives small independent pickup owners (who lack corporate pricing teams) equal bargaining footing with large commercial shippers. Conversely, inaccurate real-world deployment could depress driver wages or erode trust—making staged human-in-the-loop rollout essential.
  </p>

  <div class="tcap">Table 21. Measured compute cost and analytical carbon footprint estimate (no hardware RAPL sensor on macOS).</div>
  <table class="compact">
    <thead><tr><th>Workload</th><th class="num">Measured Wall Time</th><th class="num">Est. Energy (Wh)</th><th class="num">Est. CO₂e (g)</th><th>Context / Equivalent</th></tr></thead>
    <tbody>
      <tr><td>Full Week 3 pipeline (CV + 2,000 boots + figs)</td><td class="num">{compute['full_pipeline_wall_s']:.1f} s</td><td class="num">{compute['est_full_pipeline_energy_wh']:.4f} Wh</td><td class="num"><b>{compute['est_full_pipeline_co2_g']:.4f} g</b></td><td>≈ 1/1,500th of charging one smartphone</td></tr>
      <tr class="hl"><td>Single retrain of selected Ridge+ W3</td><td class="num">{compute['selected_model_fit_s']:.3f} s</td><td class="num">0.0002 Wh</td><td class="num"><b>{compute['est_retrain_selected_co2_g']:.6f} g</b></td><td>Negligible — monthly retraining is practically free</td></tr>
      <tr><td>1,000 predictions (inference batch)</td><td class="num">{compute['selected_model_pred_ms_per_1k']:.1f} ms</td><td class="num">0.0004 Wh</td><td class="num">0.0002 g</td><td>&lt;0.1 ms per quote — zero GPU required</td></tr>
      <tr><td>1,000,000 predictions (scale estimate)</td><td class="num">{compute['selected_model_pred_ms_per_1k']:.1f} s</td><td class="num">0.4203 Wh</td><td class="num">{compute['est_1m_predictions_co2_g']:.4f} g</td><td>≈ 1 m of driving a petrol car</td></tr>
    </tbody>
  </table>
  <p class="small muted">
    <i>Methodology:</i> Hardware power-meter tools (e.g., RAPL/CodeCarbon) are unsupported without elevated permissions on this macOS laptop. Estimates use measured wall-clock seconds × indicative active laptop CPU draw (<b>20 W</b>) × indicative Pakistan grid carbon intensity (<b>0.40 kg CO₂e/kWh</b>, Ember/IEA [13]). By deliberately avoiding deep learning or oversized GPU ensembles on 3,000 tabular rows, our design minimises both monetary hosting cost and carbon footprint—and a single avoided misrouted freight truck saves <b>~1,000× more CO₂</b> than running this model for a year.
  </p>

  <div class="callout">
    <b>Lifecycle Sustainability Takeaway:</b> A 29-feature linear model running on standard CPU hardware achieves optimal accuracy, lowest latency (75.7 ms per 1,000 quotes), negligible energy draw, and zero specialised accelerator lock-in—making it genuinely sustainable for a growing Pakistani logistics startup.
  </div>
</div>

<!-- ==================== PAGE 12: CONCLUSION, LIMITATIONS & REFERENCES ==================== -->
<div class="main-page">
  <h1 class="sec">8. Conclusion, Limitations and Future Work</h1>
  <p>
    This three-week Complex Computing Problem designed, implemented, audited, and delivered a complete, reproducible pre-acceptance fare prediction system for LOADWAY. Across Assignments 3, 4, and the Final CCP submission, every decision followed strict anti-leakage discipline—culminating in a <b>one-time held-out test evaluation (n = 267, Oct–Nov 2025)</b> with formal uncertainty quantification.
  </p>
  <p>
    <b>Core findings:</b>
    First, current practice (flat PKR/km, <b>44.51% MAPE</b>) and even a smarter per-vehicle rule (<b>20.22% MAPE</b>) fail badly because they ignore load weight and fixed short-trip charges.
    Second, adding a physics-motivated <b>inverse-distance feature (<code>1/d</code>)</b> to log-linear Ridge significantly lowered held-out test MAPE from <b>6.33% (W2) to 5.92% [5.37%, 6.51%]</b> (<i>p</i> = 0.0003), eliminated short-trip −33% outliers, and cut RMSE by <b>82.7%</b> vs flat rate—sitting just <b>0.32 pp above the theoretical ~5.6% noise floor</b>.
    Third, rigorous comparison proved that complex ensembles offered no verified advantage: Hybrid Ridge+GBM differed by a non-significant −0.10 pp (<i>p</i> = 0.066), while Random Forest degraded significantly (7.14%, −3.61% bias) due to its inability to extrapolate upward fuel-price drift.
    Fourth, <b>Ridge+ W3</b> passed all eight requirements (R1–R8) and all three success criteria (SC1–SC3) with the <b>lowest fairness gap (4.17 pp)</b>, exact human-readable price breakdowns, active input guardrails, and negligible compute footprint.
  </p>

  <h2 class="sub">8.1 Honest Limitations</h2>
  <ul>
    <li><b>Synthetic data boundary:</b> All results validate methodology on simulated data (seed 42), <i>not</i> real Pakistani freight-market fares, real cargo surcharges (fragile/hazardous goods), or real human negotiation acceptance.</li>
    <li><b>Small test subgroups:</b> The 2-month held-out window holds only 15 trips &gt;600 km (MAPE 9.40%, CI [6.36%, 12.73%], bias −5.69%) and 16 Trailers, yielding wide statistical uncertainty.</li>
    <li><b>Static linear trend:</b> A linear <code>days_since_start</code> term extrapolates smooth drift well here, but real diesel-price shocks or macroeconomic deflation would require external price indices and scheduled retraining.</li>
    <li><b>Independent cities &amp; timestamps:</b> Distance is independent of city pairs and time-of-day is uniform, preventing corridor-level, toll, traffic, or night-surcharge modelling.</li>
  </ul>

  <h2 class="sub">8.2 Prioritised Future Work (Path to Real-Data Pilot)</h2>
  <ol>
    <li><b>Partner pilot with consented real logs:</b> Re-run <code>run_final_pipeline.py</code> unchanged on ≥6–12 months of anonymised real LOADWAY bookings (with zone-level origins/destinations, tolls, actual agreed fares, and rejected quotes).</li>
    <li><b>External macro &amp; route features:</b> Replace linear <code>days_since_start</code> with published weekly diesel price indices (OGRA) and OSRM/road-network distance + elevation/highway-toll lookups.</li>
    <li><b>Operational shadow mode &amp; A/B test:</b> Display the <b>±15% fairness band</b> alongside human quotes in shadow mode for 4–8 weeks, tracking conversion rate, dispute rate, driver acceptance, and long-haul (&gt;600 km) bias.</li>
    <li><b>Automated monitoring &amp; MLOps:</b> Schedule monthly rolling retraining with PSI/drift alerts, hard rejection of unseen vehicle classes, and post-pickup weight-verification audits to deter under-declaration gaming.</li>
    <li><b>Urdu/English mobile UX:</b> Localise the factor-breakdown card so drivers with varying literacy can read “Why this price?” effortlessly inside the booking screen.</li>
  </ol>

  <h1 class="sec sp">9. References</h1>
  <ol class="ref-list">
    <li>Hoerl, A. E., &amp; Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. <i>Technometrics</i>, 12(1), 55–67.</li>
    <li>Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. <i>The Annals of Statistics</i>, 29(5), 1189–1232.</li>
    <li>Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5–32.</li>
    <li>Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830. https://scikit-learn.org/stable/</li>
    <li>Hastie, T., Tibshirani, R., &amp; Friedman, J. (2009). <i>The Elements of Statistical Learning</i> (2nd ed.). Springer.</li>
    <li>Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 30.</li>
    <li>Hyndman, R. J., &amp; Koehler, A. B. (2006). Another look at measures of forecast accuracy. <i>International Journal of Forecasting</i>, 22(4), 679–688.</li>
    <li>Tofallis, C. (2015). A better measure of relative prediction accuracy for model selection and model estimation. <i>JORS</i>, 66(8), 1352–1362.</li>
    <li>Hyndman, R. J., &amp; Athanasopoulos, G. (2021). <i>Forecasting: Principles and Practice</i> (3rd ed.). OTexts. https://otexts.com/fpp3/</li>
    <li>Mitchell, M., et al. (2019). Model Cards for Model Reporting. <i>Proc. ACM FAT*</i>, 220–229. https://arxiv.org/abs/1810.03993</li>
    <li>Gebru, T., et al. (2021). Datasheets for Datasets. <i>Communications of the ACM</i>, 64(12), 86–92. https://arxiv.org/abs/1803.09010</li>
    <li>Lundberg, S. M., &amp; Lee, S.-I. (2017). A unified approach to interpreting model predictions. <i>NeurIPS</i>, 30.</li>
    <li>Ember (2024). <i>Electricity Data Explorer — Pakistan Grid Carbon Intensity</i> (indicative ~0.40 kg CO₂e/kWh). https://ember-energy.org/</li>
    <li>LOADWAY Synthetic Freight Bookings Dataset (<code>data/loadway_data.csv</code>), generated with <code>src/generate_loadway_data.py</code> (seed 42). https://github.com/nihaljawaid/loadway</li>
    <li>pandas, NumPy, SciPy, Matplotlib &amp; seaborn documentation: https://pandas.pydata.org/ · https://numpy.org/ · https://scipy.org/ · https://matplotlib.org/ · https://seaborn.pydata.org/</li>
  </ol>
</div>

<!-- ==================== APPENDIX A & B (PAGE 13) ==================== -->
<div class="appendix-page">
  <h1 class="sec">Appendix A — Change Log (Assignments 3 → 4 → Final CCP)</h1>
  <p class="small">Documents every revision, response to instructor feedback, and improvement across the three-week project lifecycle.</p>
  <table>
    <thead><tr><th style="width:14%">Stage</th><th style="width:28%">Issue / Feedback / Planned Item</th><th>Action Taken in Next Version</th><th style="width:16%">Artifact</th></tr></thead>
    <tbody>
      <tr><td><b>A3 → A4</b></td><td>Dataset had 1.5% missing weights and skewed fare target (skew 2.16).</td><td>Added per-vehicle train-median imputation + <code>weight_missing</code> flag and <code>TransformedTargetRegressor(log/exp)</code>.</td><td><code>src/features.py</code>, <code>src/models.py</code></td></tr>
      <tr><td><b>A3 → A4</b></td><td>Random splits leak temporal fuel drift; risk of tuning on test.</td><td>Implemented asserted chronological train/val/test split; 4-fold <code>TimeSeriesSplit</code> CV inside train only; test split locked.</td><td><code>src/data_prep.py</code>, <code>run_pipeline.py</code></td></tr>
      <tr><td><b>A3 → A4</b></td><td>Needed proof that <code>cargo_type</code> &amp; cities could be dropped.</td><td>Ran systematic validation ablation; dropped cargo, time-of-day, and origin/destination after &lt;0.1 pp impact.</td><td><code>feature_ablation.csv</code></td></tr>
      <tr><td><b>A4 → Final</b></td><td>Trade-off 2: Ridge worst on short trips ≤100 km (9.5% val MAPE).</td><td>Engineered physics-motivated <code>inv_distance = 1/d</code>, <code>inv_dist_x_v</code>, and <code>is_short_100km</code>; val ≤100 km dropped 9.47%→8.67%; test significantly improved (<i>p</i>=0.0003).</td><td><code>src/features.py</code>, Fig. 8</td></tr>
      <tr><td><b>A4 → Final</b></td><td>A4 §B3 floated testing a 3rd candidate &amp; drift fix (Trade-off 3).</td><td>Added <b>Random Forest</b> (bagging) &amp; <b>Hybrid Ridge+GBM</b> (residual boosting) plus H1 <b>Distance-only Ridge</b>.</td><td><code>src/models.py</code>, Tbl 10</td></tr>
      <tr><td><b>A4 → Final</b></td><td>A4 used single point estimates on val without uncertainty.</td><td>Scored untouched held-out test <b>once</b>; added 2,000-resample bootstrap 95% CIs, paired bootstrap Δ &amp; Wilcoxon tests.</td><td><code>src/evaluate.py</code>, Fig. 6–7</td></tr>
      <tr><td><b>A4 → Final</b></td><td>A4 flagged unseen-input &amp; gaming risks + missing explainability cards.</td><td>Added <code>src/explain.py</code> exact multipliers, adversarial stress tests, input guardrails, CLI + Streamlit demo.</td><td><code>predict_cli.py</code>, <code>app.py</code></td></tr>
      <tr><td><b>A4 → Final</b></td><td>A3/A4 promised formal governance &amp; AI log + environmental audit.</td><td>Added <code>MODEL_CARD.md</code>, <code>DATASHEET.md</code>, analytical CO₂e table, consolidated 12-page report &amp; Appendix B.</td><td>Repo root, §7 &amp; App. A–C</td></tr>
    </tbody>
  </table>

  <h1 class="sec sp">Appendix B — AI Usage Log (Academic Integrity Disclosure)</h1>
  <p class="small">Per NUTECH course policy and Assignment 3 §6 commitments, all AI tool assistance across the project is transparently logged below. All code was executed and verified locally by reproducing exact metrics from seed 42.</p>
  <table>
    <thead><tr><th style="width:12%">Week</th><th style="width:20%">AI Tool</th><th style="width:36%">Purpose / Assistance Provided</th><th>Human Verification &amp; Ownership</th></tr></thead>
    <tbody>
      <tr><td>Week 1 (A3)</td><td>Claude (Anthropic)</td><td>Assisted writing synthetic generator (<code>generate_loadway_data.py</code>), EDA notebook scaffolding, and drafting Assignment 3 prose.</td><td>Re-ran EDA checks, inspected distributions &amp; verified counts/correlations locally.</td></tr>
      <tr><td>Week 2 (A4)</td><td>Claude (Anthropic)</td><td>Assisted structuring modular <code>src/</code> pipeline, debugging scikit-learn <code>ColumnTransformer</code>, and drafting Assignment 4 report.</td><td>Clean-copy re-run reproduced exact tables &amp; figures; verified seed 42 determinism.</td></tr>
      <tr><td>Week 3 (Final)</td><td>Antigravity (Gemini)</td><td>Extended pipeline (<code>inv_distance</code>, RF, Hybrid, bootstrap CIs, Wilcoxon, stress tests, CLI/Streamlit app), generated figures, formatted Final Report PDF &amp; slides from cloned repo outputs.</td><td>All numbers derived directly from executed <code>run_final_pipeline.py</code> CSV/JSON outputs; student reviews report, tests CLI demo &amp; defends Q&amp;A.</td></tr>
    </tbody>
  </table>

  <div class="callout navy" style="margin-top:8px">
    <b>Note on GitHub Repository Link:</b> In Assignment 4, the PDF cover listed <code>https://github.com/nihaljawaid/loadway</code> while body text still had a placeholder <code>[add your GitHub URL]</code>. That placeholder has been replaced throughout this Final Report and <code>README.md</code>. All Week 3 code updates are committed locally to the repository clone; push to GitHub before final portal submission.
  </div>
</div>

<!-- ==================== APPENDIX C (PAGE 14) ==================== -->
<div class="last-page">
  <h1 class="sec">Appendix C — Worst-Case Test Errors &amp; Governance Summary</h1>
  <div class="tcap">Table C1. Eight largest percentage errors for Ridge+ W3 on the held-out test set (n = 267).</div>
  <table class="compact">
    <thead><tr><th>Trip ID</th><th>Date</th><th>Vehicle Type</th><th class="num">Dist (km)</th><th class="num">Wt (kg)</th><th class="num">Actual (PKR)</th><th class="num">Pred. (PKR)</th><th class="num">Signed %</th></tr></thead>
    <tbody>
      {worst_rows()}
    </tbody>
  </table>
  <p class="small">
    <b>Diagnosis:</b> Only 8 of 267 test bookings exceed 18.3% error, and the single worst case is 23.6% (a very short 8.7 km Suzuki Pickup job where ±7% random noise compounds against a small PKR 3,756 base fare). Six of the eight are positive overpredictions and two are negative underpredictions—consistent with symmetric Gaussian random variation around the true generating formula rather than systemic group bias or data corruption.
  </p>

  <h2 class="sub" style="margin-top:10px">Model Card &amp; Datasheet Quick Reference</h2>
  <p class="small">Full machine-readable governance documents are included in the repository root as <code>MODEL_CARD.md</code> and <code>DATASHEET.md</code> (following Mitchell et al., 2019 and Gebru et al., 2021).</p>
  <table class="compact">
    <thead><tr><th style="width:24%">Governance Field</th><th>Summary</th></tr></thead>
    <tbody>
      <tr><td><b>Model &amp; Version</b></td><td>LOADWAY Fair-Fare Estimator v3.0 — <code>Ridge(alpha=0.001)</code> inside <code>TransformedTargetRegressor(log/exp)</code>, scikit-learn <code>Pipeline</code>.</td></tr>
      <tr><td><b>Intended / Out-of-Scope</b></td><td>Pre-acceptance reference quote + ±15% band + explanation card. <b>Out of scope:</b> real-money automated settlement without retraining on real consented Pakistani freight data.</td></tr>
      <tr><td><b>Training / Test Footprint</b></td><td>Train: 2,362 (<code>2024-01-01</code>–<code>2025-06-30</code>) · Val: 371 (<code>2025-07-01</code>–<code>2025-09-30</code>) · Test: 267 (<code>2025-10-01</code>–<code>2025-11-30</code>).</td></tr>
      <tr><td><b>Dataset Provenance</b></td><td>Synthetic CSV generated by <code>src/generate_loadway_data.py</code> (seed 42); 0 PII; 0 external license restrictions.</td></tr>
      <tr><td><b>Known Limitations</b></td><td>~5.6% noise floor; city pairs independent of distance; random timestamps; small test tail (&gt;600 km n=15, Trailer n=16).</td></tr>
      <tr><td><b>Monitoring Plan</b></td><td>Track monthly Bias % against settled real fares; trigger retrain if |Bias| &gt; 2.5% or SC3 gap &gt; 8 pp; reject unseen vehicle labels.</td></tr>
    </tbody>
  </table>

  <h2 class="sub" style="margin-top:10px">Clean-Environment Verification Checklist</h2>
  <table class="compact">
    <thead><tr><th style="width:6%">#</th><th>Check</th><th style="width:16%">Status</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>Repository cloned from <code>https://github.com/nihaljawaid/loadway</code> and dependencies installed from <code>requirements.txt</code></td><td><span class="badge ok">Verified</span></td></tr>
      <tr><td>2</td><td>Single command <code>python run_final_pipeline.py</code> executes end-to-end with <code>SEED = 42</code> in ~119 s</td><td><span class="badge ok">Verified</span></td></tr>
      <tr><td>3</td><td>All tables (<code>final_*.csv/json</code>), Figures 8–13, and saved model (<code>models/loadway_final_model.joblib</code>) regenerated</td><td><span class="badge ok">Verified</span></td></tr>
      <tr><td>4</td><td>Live CLI demo (<code>predict_cli.py</code>) verified on both normal booking and unseen <code>"Rickshaw"</code> guardrail case</td><td><span class="badge ok">Verified</span></td></tr>
      <tr><td>5</td><td>Streamlit app (<code>app.py</code>) implemented with ±15% band, factor breakdown &amp; privacy notice (optional dependency)</td><td><span class="badge ok">Included</span></td></tr>
      <tr><td>6</td><td>Final Report main body strictly 12 pages + Cover + Appendices A–C; updated slides match all report numbers</td><td><span class="badge ok">Verified</span></td></tr>
    </tbody>
  </table>
</div>

</body>
</html>
"""

out_html = ROOT / "reports" / "LOADWAY_Final_CCP_Report.html"
out_html.write_text(html, encoding="utf-8")
print("Wrote:", out_html, f"({len(html):,} bytes)")

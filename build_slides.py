"""Generate the updated Week 3 Final CCP Presentation Slides (16:9 widescreen .pptx)
directly from the live results and figures in loadway/reports/.

Outputs:
    reports/LOADWAY_Final_Presentation.pptx  (14 editable slides + speaker notes)
"""
import json
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"

# Palette (matches Final Report PDF)
NAVY   = RGBColor(0x1B, 0x36, 0x5D)
DARK   = RGBColor(0x0F, 0x23, 0x42)
TEAL   = RGBColor(0x0E, 0x7C, 0x7B)
MINT   = RGBColor(0x5E, 0xEA, 0xD4)
SLATE  = RGBColor(0x33, 0x41, 0x55)
MUTED  = RGBColor(0x64, 0x74, 0x8B)
LIGHT  = RGBColor(0xF1, 0xF5, 0xF9)
TEALBG = RGBColor(0xE6, 0xF7, 0xF5)
AMBER  = RGBColor(0xB4, 0x53, 0x09)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

# Load live results
test_df = pd.read_csv(RES / "final_test_results.csv")
cv_df = pd.read_csv(RES / "final_cv_summary.csv")
sig_df = pd.read_csv(RES / "final_significance_tests.csv")
gap_df = pd.read_csv(RES / "final_test_group_gap_sc3.csv")
compute = json.load(open(RES / "final_compute_cost.json"))

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def bg_rect(slide, color=WHITE):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    s.fill.solid(); s.fill.fore_color.rgb = color; s.line.fill.background()
    return s

def add_rect(slide, x, y, w, h, fill=LIGHT, border=None, radius=False):
    sh = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    s = slide.shapes.add_shape(sh, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if border:
        s.line.color.rgb = border; s.line.width = Pt(1.0)
    else:
        s.line.fill.background()
    if radius and len(s.adjustments) > 0:
        s.adjustments[0] = 0.06
    return s

def tb(slide, x, y, w, h, text, size=14, bold=False, italic=False, color=SLATE, align=PP_ALIGN.LEFT, font="Helvetica"):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic; r.font.color.rgb = color
    return box

def bullets(slide, x, y, w, h, items, size=13, color=SLATE, space=6):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run(); r1.text = "• " + lead + " "
            r1.font.name = "Helvetica"; r1.font.size = Pt(size); r1.font.bold = True; r1.font.color.rgb = NAVY
            r2 = p.add_run(); r2.text = body
            r2.font.name = "Helvetica"; r2.font.size = Pt(size); r2.font.color.rgb = color
        else:
            r = p.add_run(); r.text = "• " + item
            r.font.name = "Helvetica"; r.font.size = Pt(size); r.font.color.rgb = color
    return box

def header(slide, kicker, title, slide_num, total=14, notes=""):
    bg_rect(slide, WHITE)
    add_rect(slide, 0, 0, 13.333, 0.08, fill=TEAL)
    tb(slide, 0.6, 0.25, 10, 0.3, kicker.upper(), size=10, bold=True, color=TEAL)
    tb(slide, 0.6, 0.50, 11.8, 0.55, title, size=24, bold=True, color=NAVY)
    add_rect(slide, 0.6, 1.07, 12.13, 0.02, fill=BORDER)
    # Footer
    tb(slide, 0.6, 7.05, 9.5, 0.3, "NUTECH · DS-CCP-FINAL · LOADWAY Fare Prediction · Nihal Raza (F23608053) · Synthetic Data Only", size=9, color=MUTED)
    tb(slide, 11.4, 7.05, 1.3, 0.3, f"{slide_num} / {total}", size=9, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes

def add_img_fit(slide, path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))

def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=10.5, hl_row=None):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for c, htxt in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        r = p.add_run(); r.text = htxt
        r.font.name = "Helvetica"; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows):
        is_hl = (hl_row is not None and r_idx == hl_row)
        bg = TEALBG if is_hl else (WHITE if r_idx % 2 == 0 else LIGHT)
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.name = "Helvetica"; r.font.size = Pt(font_size)
            r.font.bold = is_hl or (c == 0)
            r.font.color.rgb = NAVY if is_hl else SLATE
    return tbl_shape

# ===================== SLIDE 1: TITLE =====================
s1 = prs.slides.add_slide(BLANK)
bg_rect(s1, DARK)
add_rect(s1, 0, 0, 0.25, 7.5, fill=TEAL)
add_rect(s1, 0.85, 1.05, 4.6, 0.42, fill=TEAL, radius=True)
tb(s1, 0.95, 1.11, 4.4, 0.3, "FINAL CCP PRESENTATION · WEEK 3 OF 3", size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
tb(s1, 0.85, 1.75, 11.5, 1.85, "LOADWAY: Fare Prediction for a\nGoods Transportation Marketplace", size=40, bold=True, color=WHITE)
tb(s1, 0.85, 3.65, 10.2, 0.9, "Complete Reproducible Solution · Leakage-Free Evaluation · Trade-off Resolution · Impact Assessment", size=18, color=RGBColor(0xDC, 0xE6, 0xF2))

kpis = [("5.92%", "Held-Out Test MAPE"), ("−82.7%", "RMSE vs Flat Baseline"), ("95.1%", "Within ±15% Band"), ("4.17 pp", "Max Group Gap (SC3)")]
for i, (v, l) in enumerate(kpis):
    kx = 0.85 + i * 2.95
    add_rect(s1, kx, 4.75, 2.7, 1.15, fill=RGBColor(0x1E, 0x3A, 0x5F), border=TEAL, radius=True)
    tb(s1, kx + 0.15, 4.88, 2.4, 0.55, v, size=28, bold=True, color=MINT, align=PP_ALIGN.CENTER)
    tb(s1, kx + 0.15, 5.45, 2.4, 0.35, l, size=11, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER)

tb(s1, 0.85, 6.32, 11.5, 0.45,
   "Nihal Raza (F23608053)   |   Instructor: Syeda Hafsa Ali   |   NUTECH Dept. of Software Engineering   |   Due: 25 Dec 2026",
   size=12.5, bold=True, color=WHITE)
tb(s1, 0.85, 6.72, 11.5, 0.35,
   "Repository: https://github.com/nihaljawaid/loadway   ·   Note: All results use documented synthetic data (seed 42).",
   size=10.5, italic=True, color=RGBColor(0xCB, 0xD5, 0xE1))
s1.notes_slide.notes_text_frame.text = "Welcome panel. Introduce LOADWAY final CCP submission covering problem, data, pipeline, held-out test evaluation, trade-offs, impact assessment, and live demo. Emphasize upfront that data is synthetic (seed 42)."

# ===================== SLIDE 2: PROBLEM & STAKEHOLDERS =====================
s2 = prs.slides.add_slide(BLANK)
header(s2, "Section 1 · Problem & Stakeholders", "Why Flat Pricing Fails Both Shippers and Drivers", 2,
       notes="Highlight the two-sided marketplace tension: customers want low prices, drivers want fair coverage for fuel/wear/load. Success criteria SC1-SC3 were set in Week 1.")
add_rect(s2, 0.6, 1.35, 5.8, 2.3, fill=LIGHT, border=BORDER, radius=True)
tb(s2, 0.85, 1.50, 5.3, 0.38, "Problem Statement", size=15, bold=True, color=NAVY)
bullets(s2, 0.85, 1.92, 5.3, 1.6, [
    "Current practice uses ad-hoc negotiation or a flat PKR/km rate.",
    "Ignores weight, vehicle class, fixed short-trip fee & fuel drift.",
    ("Result:", "disputes, abandoned bookings, and unmatched loads."),
    ("Task:", "supervised regression predicting pre-acceptance fair fare (PKR)."),
], size=12.5, space=7)

add_rect(s2, 6.8, 1.35, 5.9, 2.3, fill=TEALBG, border=TEAL, radius=True)
tb(s2, 7.05, 1.50, 5.4, 0.38, "Success Criteria (Week 1 Targets)", size=15, bold=True, color=NAVY)
bullets(s2, 7.05, 1.92, 5.4, 1.6, [
    ("SC1 (Accuracy):", "Held-out test MAPE ≤ 15% (vs B1 ≈ 44.5%)."),
    ("SC2 (Improvement):", "Test RMSE ≥ 20% below flat PKR/km baseline."),
    ("SC3 (Fairness):", "Max − min group MAPE gap ≤ 10 percentage points."),
    ("Primary Metric:", "MAPE paired with RMSE, ±15% band & Bias %."),
], size=12.5, space=7)

add_table(s2, 0.6, 3.95, 12.13, 2.75,
          ["Stakeholder", "Role", "Primary Need", "Main Conflict / Risk"],
          [
              ["Customers / Shippers", "Direct users", "Transparent, affordable pre-booking quotes", "Want lowest fares; abandon inflated quotes"],
              ["Drivers & Owners", "Direct users", "Fair pay covering fuel, wear & payload", "Underpricing erodes livelihood"],
              ["LOADWAY Ops", "Decision makers", "Conversion, trust, auditable pricing rules", "Balance liquidity vs margin & transparency"],
              ["Data Subjects", "In real logs", "Protect addresses, times & trip histories", "Exact GPS can reveal home/work"],
              ["Regulators / Society", "Oversight", "Fairness, consumer protection, data privacy", "Opaque or biased pricing complaints"],
          ],
          col_widths=[2.4, 1.7, 4.1, 3.93], font_size=11)

# ===================== SLIDE 3: DATA & EDA =====================
s3 = prs.slides.add_slide(BLANK)
header(s3, "Section 2 · Data Understanding", "Synthetic Dataset (3,000 × 9) & Key EDA Signals", 3,
       notes="Be explicit: dataset is synthetic because real LOADWAY logs are private. Generator applies ~7% noise -> ~5.59% theoretical MAPE floor. Distance r=0.63, weight r=0.73, cargo barely matters.")
bullets(s3, 0.6, 1.32, 4.35, 3.0, [
    ("Origin:", "Synthetic Python generator, seed 42 (no PII, open datasheet)."),
    ("Skew:", "Fare PKR 3,127–129,881 (skew 2.16) → model log(fare)."),
    ("Missingness:", "45 missing weights (1.5%) → per-vehicle train median."),
    ("Outliers:", "Kept all genuine long hauls & heavy trailers."),
    ("Noise floor:", "~7% multiplicative noise → ~5.6% Bayes MAPE floor."),
    ("Caveat:", "Cities independent of distance; no real tolls/traffic."),
], size=12, space=8)
add_img_fit(s3, FIG / "fig2.png", 5.1, 1.25, 4.2, 2.75)
add_img_fit(s3, FIG / "fig4.png", 9.4, 1.25, 3.35, 2.75)
add_img_fit(s3, FIG / "fig3.png", 0.6, 4.20, 12.13, 2.65)
tb(s3, 0.6, 6.73, 12.1, 0.25, "Vehicle medians span ~4.8× (PKR 9,340–44,478) while cargo medians span <10% (PKR 16,126–17,743) — guiding feature ablation.", size=10, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

# ===================== SLIDE 4: ARCHITECTURE & SPLIT =====================
s4 = prs.slides.add_slide(BLANK)
header(s4, "Section 3 · Solution Design", "Modular, Leakage-Free End-to-End Pipeline", 4,
       notes="Highlight the chronological split barrier: train 18 months (2,362), validation 3 months (371), held-out test 2 months (267) evaluated strictly ONCE.")
add_img_fit(s4, FIG / "fig_architecture_final.png", 0.6, 1.25, 12.13, 3.55)
add_table(s4, 0.6, 4.95, 12.13, 1.85,
          ["Split", "Date Window", "Rows", "Missing Wt", "Permitted Use"],
          [
              ["Train", "1 Jan 2024 – 30 Jun 2025 (18 mo)", "2,362", "34 (1.4%)", "Fit medians, scalers, models & 4-fold TimeSeriesSplit CV"],
              ["Validation", "1 Jul 2025 – 30 Sep 2025 (3 mo)", "371", "6 (1.6%)", "Feature ablation (inv_distance), data checks, lock manifest"],
              ["Test (held out)", "1 Oct 2025 – 30 Nov 2025 (2 mo)", "267", "5 (1.9%)", "Scored ONCE after all design decisions locked"],
          ],
          col_widths=[1.8, 3.2, 0.9, 1.3, 4.93], font_size=11, hl_row=2)

# ===================== SLIDE 5: WEEK 3 UPGRADES & CV =====================
s5 = prs.slides.add_slide(BLANK)
header(s5, "Section 4 · Implementation", "Week 3 Physics Feature (1/d) & 4-Fold Time-Series CV", 5,
       notes="Explain why inv_distance works: log(2500 + d*b) ≈ log(d*b) + 2500/(d*b). On validation, Ridge dropped 6.75%→6.38% and short trips ≤100km dropped 9.47%→8.67% BEFORE looking at test.")
add_rect(s5, 0.6, 1.30, 5.7, 2.35, fill=TEALBG, border=TEAL, radius=True)
tb(s5, 0.85, 1.45, 5.2, 0.35, "Key Week 3 Upgrade: Short-Trip Feature", size=14.5, bold=True, color=NAVY)
bullets(s5, 0.85, 1.86, 5.2, 1.6, [
    "Week 2 Ridge was worst on short trips ≤100 km (9.47% val MAPE).",
    "Physics: fixed PKR 2,500 base fee bends log(fare) like 1 / distance.",
    "Added inv_distance = 1/d, inv_dist_x_v, and is_short_100km.",
    ("Validation gain:", "6.75% → 6.38% overall; 9.47% → 8.67% ≤100 km."),
], size=12, space=6)

add_rect(s5, 6.6, 1.30, 6.13, 2.35, fill=LIGHT, border=BORDER, radius=True)
tb(s5, 6.85, 1.45, 5.6, 0.35, "Pre-Registered Selection Rule (Locked Before Test)", size=14.5, bold=True, color=NAVY)
bullets(s5, 6.85, 1.86, 5.6, 1.6, [
    "Rule from Week 2: prefer interpretable Ridge+ W3 unless a black-box ensemble beats it by ≥ 1.0 pp MAPE on validation.",
    ("Best ensemble on val:", "Hybrid Ridge+GBM = 6.33% vs Ridge+ W3 = 6.38%."),
    ("Margin:", "Only 0.05 pp (< 1.0 pp threshold) → lock Ridge+ W3."),
    "Zero retuning or feature changes after viewing held-out test.",
], size=12, space=6)

cv_rows = []
for _, d in cv_df.iterrows():
    bp = d["best_params"].replace("regressor__reg__", "").replace("{", "").replace("}", "").replace('"', "")
    cv_rows.append([d["model"], bp[:48], f"{d['cv_MAPE_mean_%']:.3f}% ± {d['cv_MAPE_std_%']:.3f}%", f"{d['grid_search_s']:.1f} s"])
add_table(s5, 0.6, 3.92, 12.13, 2.65,
          ["Model Family", "Best CV Hyperparameters (Train Only)", "4-Fold TSCV MAPE", "Search Time"],
          cv_rows, col_widths=[3.1, 4.9, 2.53, 1.6], font_size=10.5, hl_row=1)
tb(s5, 0.6, 6.66, 12.1, 0.3, "Adding inv_distance also cut CV fold std nearly 5× (0.226% → 0.050%), confirming high stability across time windows.", size=10.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

# ===================== SLIDE 6: HELD-OUT TEST RESULTS =====================
s6 = prs.slides.add_slide(BLANK)
header(s6, "Section 5 · Evaluation", "One-Time Held-Out Test Results (n = 267, Oct–Nov 2025)", 6,
       notes="Walk through Table + Fig 8. Emphasize 95% bootstrap CIs (2,000 resamples). Ridge+ W3 is 5.92% MAPE — only 0.32 pp above the 5.59% theoretical noise floor!")
add_img_fit(s6, FIG / "fig8_final_test_comparison.png", 0.55, 1.22, 12.2, 3.35)
t_rows = []
for _, d in test_df.iterrows():
    nm = d["model"] + (" ★" if "Ridge+ W3" in d["model"] else "")
    t_rows.append([
        nm,
        f"{d['MAPE_%']:.2f}% [{d['MAPE_ci_low']:.2f}, {d['MAPE_ci_high']:.2f}]",
        f"{d['RMSE_PKR']:,.0f}",
        f"{d['R2']:.2f}",
        f"{d['Within15_%']:.1f}%",
        f"{d['Bias_%']:+.2f}%",
        f"{d['RMSE_cut_vs_B1_%']:.1f}%",
    ])
add_table(s6, 0.6, 4.65, 12.13, 2.25,
          ["Model", "MAPE % [95% CI]", "RMSE (PKR)", "R²", "Within ±15%", "Bias %", "RMSE Cut vs B1"],
          t_rows, col_widths=[2.75, 2.65, 1.35, 0.8, 1.45, 1.23, 1.9], font_size=9.5, hl_row=4)

# ===================== SLIDE 7: SIGNIFICANCE & RESIDUALS =====================
s7 = prs.slides.add_slide(BLANK)
header(s7, "Section 5 · Statistical Rigour", "Are Model Differences Real or Just Noise?", 7,
       notes="Highlight the Wilcoxon & paired bootstrap findings: Ridge+ W3 significantly beats W2 Ridge (p=0.0003) and RF (p<0.0001), and is statistically tied with Hybrid Ridge+GBM (p=0.066).")
add_img_fit(s7, FIG / "fig9_bootstrap_diffs.png", 0.55, 1.22, 12.2, 2.75)
add_img_fit(s7, FIG / "fig13_residuals_test.png", 0.55, 4.05, 12.2, 2.65)
tb(s7, 0.6, 6.72, 12.1, 0.25, "Centre residual zoom: inv_distance eliminates W2’s −33% and −26% ultra-short-trip underpricing errors (<30 km).", size=10, italic=True, color=NAVY, align=PP_ALIGN.CENTER)

# ===================== SLIDE 8: DRIFT & SC/REQ CHECK =====================
s8 = prs.slides.add_slide(BLANK)
header(s8, "Section 5 · Drift & Traceability", "Price-Drift Robustness & All Requirements Met", 8,
       notes="Tree models cannot extrapolate upward fuel drift: RF drops to -4.11% bias and GBM to -2.19% by Nov 2025, underpricing drivers! Ridge+ W3 stays within ±1%.")
add_img_fit(s8, FIG / "fig11_drift_by_month.png", 0.55, 1.25, 7.6, 3.65)
add_rect(s8, 8.35, 1.35, 4.35, 3.45, fill=LIGHT, border=BORDER, radius=True)
tb(s8, 8.55, 1.50, 3.95, 0.35, "Nov 2025 Drift (5 mo after train)", size=14, bold=True, color=NAVY)
bullets(s8, 8.55, 1.92, 3.95, 2.6, [
    ("Random Forest:", "−4.11% bias (severe driver underpricing)"),
    ("GBM (log):", "−2.19% bias (drifted 3.76 pp since Jul)"),
    ("Ridge+ W3:", "−0.82% bias (within ±1% every month)"),
    ("Production fix:", "monthly rolling retrain + OGRA diesel index"),
], size=12, space=8)

add_table(s8, 0.6, 5.05, 12.13, 1.80,
          ["Requirement / Hypothesis", "Target", "Final Evidence", "Status"],
          [
              ["SC1 / R2 · SC2 / R3", "MAPE ≤15% · RMSE ≥20% cut", "5.92% [5.37–6.51%] · PKR 2,249 (−82.7% vs B1)", "MET"],
              ["SC3 / R4 (Fairness)", "Max group gap ≤ 10 pp", "4.17 pp (dist), 1.24 pp (veh), 0.61 pp (wt)", "MET"],
              ["R1, R5, R6, R7, R8", "No leak, explain, privacy, repro, <5m", "All verified · 0.04 s fit · 119 s full run", "MET"],
              ["H1 · H2 · H3", "Dist-only, wt+veh, rare groups", "H1/H2 supported · H3 partly met (Trailer 5.5%)", "CHECKED"],
          ],
          col_widths=[2.65, 2.95, 5.13, 1.4], font_size=10, hl_row=0)

# ===================== SLIDE 9: TRADE-OFF RESOLUTION =====================
s9 = prs.slides.add_slide(BLANK)
header(s9, "Section 6 · Trade-off Resolution", "Seven Evidence-Based Decisions & What We Gave Up", 9,
       notes="Cover all 4 Week-2 trade-offs plus 3 new Week-3 trade-offs. Stress stakeholder conflict handling (zero bias + ±15% band balances customers and drivers).")
add_table(s9, 0.6, 1.35, 12.13, 5.15,
          ["Trade-off", "Evidence", "Decision", "Given Up"],
          [
              ["1. Accuracy vs. Interpretability", "Hybrid 5.82% vs Ridge+ 5.92% (Δ=−0.10 pp, p=0.066)", "Select Ridge+ W3 (exact explainer)", "0.10 pp non-sig. point edge"],
              ["2. Accuracy vs. Group Fairness", "W2 ≤100 km 9.47% → W3 8.67%; test gap 4.17 pp", "Add 1/d inside Ridge+ W3", "8 extra cols; −5.7% >600 km tail"],
              ["3. In-Period Fit vs. Drift", "Nov bias: RF −4.11%, GBM −2.19% vs Ridge+ −0.82%", "Linear trend + monthly retrain plan", "Shock fuel drops need external index"],
              ["4. Utility vs. Privacy", "Adding cities: Ridge 7.24% vs 7.20% (no gain)", "Drop origin & destination completely", "Corridor toll premiums if real later"],
              ["5. Customer vs. Driver Bias", "Test bias: −0.11% [−0.84, +0.62] (contains 0)", "Log target + ±15% fairness band", "~0.2% Jensen median offset"],
              ["6. Simplicity vs. Safety", "'Rickshaw' silently gave PKR 20.6k (−23.5%)", "Input guardrail flags OOD/unseen", "Manual review queue for edge cases"],
              ["7. Reproducibility vs. Realism", "Real data private; seed 42 reproduces 100%", "Open synthetic CSV + disclaimer", "Cannot claim real market accuracy"],
          ],
          col_widths=[2.75, 3.85, 3.1, 2.43], font_size=10.2, hl_row=0)
tb(s9, 0.6, 6.62, 12.1, 0.3, "Bonus: Ridge+ W3 achieved the LOWEST SC3 max group gap (4.17 pp) across every model tested (vs B1 58.3 pp, B2 41.5 pp, GBM 4.7 pp).", size=10.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

# ===================== SLIDE 10: IMPACT — FAIRNESS & PRIVACY =====================
s10 = prs.slides.add_slide(BLANK)
header(s10, "Section 7 · Impact Assessment", "Privacy, Data Protection & Subgroup Fairness Audit", 10,
       notes="Be transparent about n<50 subgroups: >600 km (n=15) has 9.40% MAPE with CI up to 12.73% and -5.69% bias. Highlight data minimisation and Pakistan PECA/draft PDPA alignment.")
add_img_fit(s10, FIG / "fig10_fairness_ci.png", 0.5, 1.25, 12.3, 3.65)
add_rect(s10, 0.6, 5.05, 5.9, 1.80, fill=LIGHT, border=BORDER, radius=True)
tb(s10, 0.85, 5.18, 5.4, 0.32, "Privacy & Data Protection", size=13.5, bold=True, color=NAVY)
bullets(s10, 0.85, 5.52, 5.4, 1.25, [
    "Zero PII today (synthetic, owned by group, no 3rd-party license).",
    "City pairs dropped (data minimisation at zero accuracy cost).",
    "Real launch needs consent, zone coarsening & k-anonymity.",
], size=11.5, space=5)
add_rect(s10, 6.8, 5.05, 5.9, 1.80, fill=RGBColor(0xFF, 0xFB, 0xEB), border=RGBColor(0xD9, 0x77, 0x06), radius=True)
tb(s10, 7.05, 5.18, 5.4, 0.32, "Honest Fairness Caveats (n < 50)", size=13.5, bold=True, color=AMBER)
bullets(s10, 7.05, 5.52, 5.4, 1.25, [
    "SC3 passes overall (max gap 4.17 pp ≤ 10 pp limit).",
    ">600 km (n=15): 9.40% MAPE [6.36–12.73%], Bias −5.69%.",
    "Needs larger tail sample + warning banner in production.",
], size=11.5, space=5)

# ===================== SLIDE 11: EXPLAINABILITY =====================
s11 = prs.slides.add_slide(BLANK)
header(s11, "Section 7 · Transparency", "Exact, Customer-Readable Fare Explanations", 11,
       notes="For a linear model on log(fare), β_j*z_j equals the exact Shapley value! Exponentiating turns log effects into plain multipliers that drivers and customers understand.")
add_img_fit(s11, FIG / "fig12_explainability.png", 0.5, 1.25, 12.3, 4.35)
add_rect(s11, 0.6, 5.75, 12.13, 1.1, fill=TEALBG, border=TEAL, radius=True)
tb(s11, 0.85, 5.88, 11.6, 0.85,
   "Plain-Language Quote Card Example (6-Wheeler, 300 km, 6,000 kg):  “Suggested fare: PKR 26,853 (fairness band: PKR 22,825–30,881).\n"
   "Compared with a typical booking (PKR 18,831): distance +17.2%, vehicle class +10.3%, load weight +8.7%, fuel trend +5.5%, short-trip fee −3.9%.”\n"
   "Cross-check: GBM permutation importance agrees (distance +50.2 pp, weight +45.0 pp, vehicle +6.7 pp; cargo/cities/ID = 0.0 pp).",
   size=12, bold=False, color=NAVY)

# ===================== SLIDE 12: SECURITY & ENVIRONMENT =====================
s12 = prs.slides.add_slide(BLANK)
header(s12, "Section 7 · Security & Sustainability", "Adversarial Stress Tests & Carbon Footprint", 12,
       notes="Stress test proves weight under-declaration cuts quotes by -17.4%, and unseen vehicle class Rickshaw needs explicit rejection guardrails. Compute cost is negligible: ~0.27 g CO2e per full pipeline run.")
add_table(s12, 0.6, 1.35, 7.6, 3.65,
          ["Stress Scenario", "Pred. Fare", "vs Base", "Guardrail"],
          [
              ["Baseline 6-Wh. (300 km, 6 t)", "PKR 26,853", "0.0%", "Pass"],
              ["Under-declare wt (−25%)", "PKR 24,550", "−8.6%", "Pickup verify"],
              ["Under-declare wt (−50%)", "PKR 22,171", "−17.4%", "Pickup verify"],
              ["Missing weight (NaN)", "PKR 26,097", "−2.8%", "Auto-imputed"],
              ["Extreme short (5 km)", "PKR 16,538", "−38.4%", "FLAGGED"],
              ["Extreme long (2,500 km)", "PKR 238,241", "+787%", "FLAGGED"],
              ["Overweight (50,000 kg)", "PKR 193,521", "+621%", "FLAGGED"],
              ["Unseen class ('Rickshaw')", "PKR 20,551", "−23.5%", "FLAGGED"],
          ],
          col_widths=[2.95, 1.6, 1.25, 1.8], font_size=10, hl_row=7)

add_rect(s12, 8.45, 1.35, 4.28, 3.65, fill=LIGHT, border=BORDER, radius=True)
tb(s12, 8.68, 1.50, 3.8, 0.35, "Compute & CO₂e (Analytical)", size=14, bold=True, color=NAVY)
bullets(s12, 8.68, 1.92, 3.8, 2.8, [
    ("Full pipeline:", f"{compute['full_pipeline_wall_s']:.1f} s → {compute['est_full_pipeline_co2_g']:.4f} g CO₂e"),
    ("Single retrain:", f"{compute['selected_model_fit_s']:.3f} s → <0.0001 g CO₂e"),
    ("Inference:", f"{compute['selected_model_pred_ms_per_1k']:.1f} ms / 1,000 quotes"),
    ("1M quotes:", f"{compute['est_1m_predictions_co2_g']:.3f} g CO₂e (~1 m car drive)"),
    ("Assumption:", "20 W laptop TDP × 0.40 kg/kWh (Ember PK grid)."),
], size=11.5, space=8)

add_rect(s12, 0.6, 5.25, 12.13, 1.50, fill=TEALBG, border=TEAL, radius=True)
tb(s12, 0.85, 5.40, 11.6, 0.32, "Societal & Lifecycle Impact", size=14, bold=True, color=NAVY)
tb(s12, 0.85, 5.76, 11.6, 0.85,
   "Gives small independent pickup owners transparent bargaining parity with commercial shippers, reduces haggling & empty-return waste, and avoids GPU/deep-learning overhead. "
   "A single avoided misrouted freight truck saves ~1,000× more CO₂ than running Ridge+ W3 for an entire year.",
   size=12.5, color=SLATE)

# ===================== SLIDE 13: LIVE DEMO =====================
s13 = prs.slides.add_slide(BLANK)
header(s13, "Working Demonstration", "Live CLI & Streamlit Fair-Fare Estimator", 13,
       notes="RUN LIVE DEMO HERE! Either run `python predict_cli.py` in terminal (shown on left) or `streamlit run app.py` in browser. Also show the Rickshaw guardrail output on right.")
add_rect(s13, 0.6, 1.35, 6.0, 4.95, fill=RGBColor(0x0F, 0x17, 0x2A), border=TEAL, radius=True)
tb(s13, 0.85, 1.50, 5.5, 0.32, "$ python predict_cli.py  (Normal Booking)", size=12, bold=True, color=MINT, font="Menlo")
tb(s13, 0.85, 1.92, 5.5, 4.2,
   "==================================================\n"
   "LOADWAY Fare Estimate | Model: Ridge+ W3 (log)\n"
   "Held-out test MAPE: 5.92% | RMSE: PKR 2,249\n"
   "==================================================\n"
   "Vehicle : 6-Wheeler Truck\n"
   "Distance: 300.0 km | Weight: 6,000 kg | 2025-11-15\n\n"
   "  Suggested fair fare : PKR 26,853\n"
   "  ±15% fairness band  : PKR 22,825 – PKR 30,881\n"
   "  (Baseline typical booking: PKR 18,831)\n\n"
   "Factor breakdown:\n"
   "  - Distance & route scale      1.17x  ( +17.2%)\n"
   "  - Short-trip minimum charge   0.96x  (  -3.9%)\n"
   "  - Load weight                 1.09x  (  +8.7%)\n"
   "  - Vehicle class & slope       1.10x  ( +10.3%)\n"
   "  - Fuel / time trend           1.05x  (  +5.5%)",
   size=10.5, color=RGBColor(0xE2, 0xE8, 0xF0), font="Menlo")

add_rect(s13, 6.85, 1.35, 5.88, 3.25, fill=RGBColor(0x0F, 0x17, 0x2A), border=RGBColor(0xD9, 0x77, 0x06), radius=True)
tb(s13, 7.1, 1.50, 5.4, 0.32, "$ python predict_cli.py  (Guardrail Case)", size=12, bold=True, color=RGBColor(0xFC, 0xD3, 0x4D), font="Menlo")
tb(s13, 7.1, 1.92, 5.4, 2.5,
   "Vehicle : Rickshaw  (UNSEEN)\n"
   "Distance: 12.0 km | Weight: missing (imputed)\n"
   "Suggested fair fare : PKR 4,445\n"
   "  - Short-trip min charge : 1.67x (+66.7%)\n\n"
   "Guardrail warnings:\n"
   "  [!] Unseen vehicle class 'Rickshaw' ->\n"
   "      falls back to global encoding;\n"
   "      flag for manual quote.",
   size=10.5, color=RGBColor(0xFE, 0xF3, 0xC7), font="Menlo")

add_rect(s13, 6.85, 4.82, 5.88, 1.48, fill=LIGHT, border=BORDER, radius=True)
tb(s13, 7.1, 4.97, 5.4, 0.32, "Interactive Web App (Optional)", size=13, bold=True, color=NAVY)
tb(s13, 7.1, 5.32, 5.4, 0.85, "pip install streamlit && streamlit run app.py\nReuses models/loadway_final_model.joblib with live sliders, ±15% band, factor breakdown & privacy notice.", size=11.5, color=SLATE)
tb(s13, 0.6, 6.50, 12.1, 0.35, "Reproduce entire project:   python run_final_pipeline.py   (SEED = 42 · ~2 min · zero manual steps)", size=11.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER, font="Menlo")

# ===================== SLIDE 14: CONCLUSION & ROADMAP =====================
s14 = prs.slides.add_slide(BLANK)
header(s14, "Section 8 · Summary & Next Steps", "Conclusion, Honest Limitations & Real-Data Roadmap", 14,
       notes="Wrap up cleanly, reiterate synthetic data boundary, highlight readiness for Q&A on any part of the project (pipeline, statistics, fairness, trade-offs, security).")
add_rect(s14, 0.6, 1.35, 5.85, 3.0, fill=TEALBG, border=TEAL, radius=True)
tb(s14, 0.85, 1.50, 5.35, 0.36, "Key Takeaways", size=16, bold=True, color=NAVY)
bullets(s14, 0.85, 1.95, 5.35, 2.25, [
    ("5.92% test MAPE [5.37–6.51%]:", "−82.7% RMSE vs flat rate; ~0.32 pp above noise floor."),
    ("1/d feature mattered:", "Significant −0.41 pp gain vs W2 Ridge (p = 0.0003)."),
    ("Simplicity won fairly:", "Hybrid tied (p = 0.066); RF drifted (−4.11% Nov bias)."),
    ("All goals met:", "SC1–SC3, R1–R8, lowest gap (4.17 pp), <0.3 g CO₂e."),
], size=12.5, space=9)

add_rect(s14, 6.8, 1.35, 5.93, 3.0, fill=RGBColor(0xFF, 0xFB, 0xEB), border=RGBColor(0xD9, 0x77, 0x06), radius=True)
tb(s14, 7.05, 1.50, 5.4, 0.36, "Honest Limitations", size=16, bold=True, color=AMBER)
bullets(s14, 7.05, 1.95, 5.4, 2.25, [
    "Synthetic data only — does not prove real market fares.",
    "Small test tail: >600 km (n=15), Trailers (n=16), missing wt (n=5).",
    "Linear time trend cannot absorb sudden fuel shocks alone.",
    "No real tolls, road quality, cargo risk, or city-pair distances.",
], size=12.5, space=9)

add_rect(s14, 0.6, 4.62, 12.13, 1.68, fill=LIGHT, border=BORDER, radius=True)
tb(s14, 0.85, 4.76, 11.6, 0.34, "Prioritised Roadmap to Production Pilot", size=15, bold=True, color=NAVY)
steps = [("1. Real Pilot", "6–12 mo consented\nanonymised logs"), ("2. Macro & Routes", "OGRA diesel index\n+ road distances"), ("3. Shadow Mode", "4–8 wk A/B test\nwith ±15% band"), ("4. MLOps & UX", "Monthly retrain +\nUrdu/English cards")]
for i, (st_t, st_d) in enumerate(steps):
    sx = 0.85 + i * 2.95
    add_rect(s14, sx, 5.18, 2.7, 0.92, fill=WHITE, border=TEAL, radius=True)
    tb(s14, sx + 0.1, 5.26, 2.5, 0.30, st_t, size=12, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    tb(s14, sx + 0.1, 5.56, 2.5, 0.48, st_d, size=10.5, color=SLATE, align=PP_ALIGN.CENTER)

tb(s14, 0.6, 6.48, 12.13, 0.40, "Thank You!   Questions & Discussion   ·   https://github.com/nihaljawaid/loadway", size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

out_pptx = ROOT / "reports" / "LOADWAY_Final_Presentation.pptx"
prs.save(str(out_pptx))
print("Saved PPTX:", out_pptx, f"({len(prs.slides)} slides, {out_pptx.stat().st_size:,} bytes)")

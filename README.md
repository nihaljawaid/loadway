# LOADWAY: Fare Prediction for a Goods Transportation Marketplace

**NUTECH | Department of Software Engineering | Data Science (Theory) — Final CCP Submission (Week 3 of 3)**
- **Student:** Nihal Raza (`F23608053`)
- **Instructor:** Syeda Hafsa Ali
- **Repository:** https://github.com/nihaljawaid/loadway
- **Due:** 25 December 2026

Given pre-acceptance booking attributes (`distance_km`, `weight_kg`, `vehicle_type`, booking date), LOADWAY predicts a **fair market fare (PKR)**, shows a **±15% fairness band**, and provides a **human-readable factor breakdown** for both customers and drivers.

> **Important:** The dataset (`data/loadway_data.csv`, 3,000 × 9, seed 42) is **synthetic**. All metrics measure performance on synthetic bookings (theoretical noise floor ~5.6% MAPE) and do **not** represent real Pakistani freight-market accuracy. See [DATASHEET.md](DATASHEET.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Repository Layout

| Path | Purpose |
|---|---|
| `data/loadway_data.csv` | Synthetic dataset (3,000 rows × 9 columns, `2024-01-01` to `2025-11-30`) |
| `src/config.py` | Fixed random seed (`SEED = 42`), paths, and temporal split boundaries |
| `src/data_prep.py` | Schema check, validation, cleaning, and asserted time-based split |
| `src/features.py` | Leak-free `FeatureBuilder` (per-vehicle median imputation, logs, `inv_distance`, interactions) |
| `src/models.py` | Baselines (`B1`, `B2`), `H1` distance-only, `Ridge W2`, `Ridge+ W3`, `Random Forest`, `GBM`, `Hybrid Ridge+GBM` |
| `src/evaluate.py` | Metrics, percentile bootstrap CIs, paired bootstrap + Wilcoxon tests, group fairness CIs |
| `src/explain.py` | Exact Ridge log-space contributions, multiplicative factor breakdowns, input guardrails |
| `src/eda.py`, `notebooks/01_eda.ipynb` | Assignment 3 data-quality audit and Figures 1–4 |
| `run_pipeline.py` | Original Assignment 4 pipeline (preserved for reproducibility) |
| `run_final_pipeline.py` | **Final Week 3 single entry point** (CV, test once, CIs, drift, stress tests, Figures 8–13) |
| `predict_cli.py` | Lightweight CLI demo with factor breakdown and guardrail warnings |
| `app.py` | Interactive Streamlit web demo (optional: `pip install streamlit`) |
| `MODEL_CARD.md`, `DATASHEET.md` | Governance documentation (Mitchell et al., 2019; Gebru et al., 2021) |
| `models/loadway_final_model.joblib` | Saved final `Ridge+ W3 (log)` pipeline artifact |
| `reports/` | Final Report PDF, updated presentation slides, `figures/`, and `results/` CSV/JSON tables |

## Quickstart (Reproduce Everything End to End)

```bash
git clone https://github.com/nihaljawaid/loadway.git
cd loadway
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda              # Assignment 3 audit + Figures 1–4 (~5 s)
python run_pipeline.py         # Assignment 4 baseline results (preserved)
python run_final_pipeline.py   # Final Week 3 pipeline (~2 min; writes final_* + Fig 8–13)
python predict_cli.py --vehicle "6-Wheeler Truck" --distance 300 --weight 6000 --date 2025-11-15
```

Optional interactive web app:
```bash
pip install streamlit
streamlit run app.py
```

To regenerate the synthetic CSV from scratch: `cd data && python ../src/generate_loadway_data.py`.

## Final Held-Out Test Summary (`n = 267`, 1 Oct – 30 Nov 2025, Evaluated Once)

| Model | MAPE % (95% CI) | RMSE PKR (95% CI) | R² | Within ±15% | Bias % | RMSE vs B1 |
|---|---|---:|---:|---:|---:|---:|
| B1 Flat PKR/km | 44.51% (40.58–48.54) | 13,016 | 0.34 | 18.0% | +11.8% | 0.0% |
| B2 Per-vehicle PKR/km | 20.22% (18.17–22.19) | 5,606 | 0.88 | 46.4% | −12.6% | −56.9% |
| H1 Distance-only Ridge | 38.48% (35.38–41.63) | 13,006 | 0.34 | 21.7% | +8.0% | −0.1% |
| Ridge W2 (log) | 6.33% (5.72–6.97) | 2,377 | 0.98 | 94.0% | −0.4% | −81.7% |
| **Ridge+ W3 (log)\*** | **5.92% (5.37–6.51)** | **2,249** | **0.98** | **95.1%** | **−0.1%** | **−82.7%** |
| Random Forest (log) | 7.14% (6.53–7.76) | 2,819 | 0.97 | 91.4% | −3.6% | −78.3% |
| GBM (log) | 6.34% (5.74–6.94) | 2,318 | 0.98 | 92.5% | −1.1% | −82.2% |
| Hybrid Ridge+GBM | 5.82% (5.25–6.43) | 2,235 | 0.98 | 95.1% | −0.2% | −82.8% |

\* **Selected final model (`Ridge+ W3`)** chosen via pre-registered interpretability rule on validation before scoring the test set. It significantly beats B1, B2, H1, Ridge W2 (`p = 0.0003`), and Random Forest (`p < 0.0001`), while matching Hybrid Ridge+GBM (`Δ = −0.10 pp`, `p = 0.066`, not significant) with full transparency and the lowest SC3 group gap (**4.17 pp**).

## Notes
- Fixed seed `SEED = 42` in `src/config.py`. No private/personal data is included.
- Full AI usage log is documented in Appendix B of the Final Report.

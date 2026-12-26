"""LOADWAY fare prediction - complete reproducible Week 3 Final CCP pipeline.

Usage:
    python run_final_pipeline.py

Workflow (strictly prevents held-out test leakage):
  1. Ingestion, validation, cleaning and asserted temporal split
  2. Feature-set check on Train + Validation ONLY (including Week 3 inv_distance)
  3. 4-fold TimeSeriesSplit CV hyperparameter search on Train ONLY
  4. Lock final model selection manifest using pre-registered CV/Val rule
  5. ONE-TIME held-out test evaluation (2025-10-01 .. 2025-11-30, n=267)
     with 95% bootstrap CIs, paired significance tests, SC1-SC3 & H1-H3 checks
  6. Explainability (coefficients, sample breakdowns, permutation importance),
     monthly drift, adversarial stress tests, and compute/carbon estimate
  7. Save final model artifact (models/loadway_final_model.joblib) and Figures 8-13

Outputs:
    reports/results/final_*.csv|json
    reports/figures/fig8_*.png .. fig13_*.png
    models/loadway_final_model.joblib
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src import config as C
from src import data_prep as D
from src import evaluate as E
from src import explain as EX
from src import features as F
from src import models as M

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

MODEL_DIR = C.ROOT / "models"
C.FIG_DIR.mkdir(parents=True, exist_ok=True)
C.RES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(C.SEED)

# Consistent color palette across all figures
PAL = {
    "navy": "#1B365D",
    "teal": "#0E7C7B",
    "amber": "#D97706",
    "coral": "#C2410C",
    "slate": "#64748B",
    "purple": "#6D28D9",
    "green": "#15803D",
    "light_gray": "#CBD5E1",
}

Xf = lambda d: d.drop(columns=["fare"])
yf = lambda d: d["fare"]

def main():
    t_pipeline_start = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Data ingestion, cleaning, and asserted temporal split
    # ------------------------------------------------------------------
    raw = D.load_raw()
    df = D.clean(raw)
    train, val, test = D.time_split(df)

    print("=" * 72)
    print("LOADWAY WEEK 3 FINAL PIPELINE (SEED = %d)" % C.SEED)
    print("=" * 72)
    print(f"Rows -> total: {len(df)} | train: {len(train)} | val: {len(val)} | test: {len(test)}")
    print(f"Dates -> train: {train.date.min().date()}..{train.date.max().date()} | "
          f"val: {val.date.min().date()}..{val.date.max().date()} | "
          f"test: {test.date.min().date()}..{test.date.max().date()}")

    # ------------------------------------------------------------------
    # 2. Feature engineering check (TRAIN -> VAL only; TEST UNTOUCHED)
    # ------------------------------------------------------------------
    feat_cfgs = [
        ("Distance only (H1 check)", dict(distance_only=True)),
        ("Core (no interactions)", dict()),
        ("Core + cargo_type", dict(use_cargo=True)),
        ("Core + hour/weekday/month", dict(use_time_of_day=True)),
        ("Core + origin/destination", dict(use_cities=True)),
        ("Core + vehicle interactions (W2)", dict(use_interactions=True)),
        ("Core + interactions + inv_dist (W3)", dict(use_interactions=True, use_inv_dist=True)),
        ("Core minus time trend", dict(use_trend=False)),
        ("Core minus weight features", dict(use_weight=False)),
    ]
    abl_rows = []
    for label, kw in feat_cfgs:
        row = {"feature_set": label}
        if kw.get("distance_only"):
            mr = M.distance_only_model(alpha=0.1).fit(Xf(train), yf(train))
            pr = mr.predict(Xf(val))
            row["Ridge_val_MAPE_%"] = E.metrics(yf(val), pr)["MAPE_%"]
            row["Ridge_val_short_<=100km_%"] = E.group_mape(val, pr, "distance_band").loc["<=100 km", "MAPE_%"]
            row["GBM_val_MAPE_%"] = np.nan
        else:
            mr = M.ridge_model(alpha=0.001, **kw).fit(Xf(train), yf(train))
            pr = mr.predict(Xf(val))
            row["Ridge_val_MAPE_%"] = E.metrics(yf(val), pr)["MAPE_%"]
            row["Ridge_val_short_<=100km_%"] = E.group_mape(val, pr, "distance_band").loc["<=100 km", "MAPE_%"]
            mg = M.gbm_model(learning_rate=0.1, max_depth=6, max_iter=200,
                             min_samples_leaf=20, **kw).fit(Xf(train), yf(train))
            pg = mg.predict(Xf(val))
            row["GBM_val_MAPE_%"] = E.metrics(yf(val), pg)["MAPE_%"]
        abl_rows.append(row)
    abl_df = pd.DataFrame(abl_rows).round(2)
    abl_df.to_csv(C.RES_DIR / "final_feature_ablation.csv", index=False)
    print("\n--- Feature Ablation (Validation only) ---")
    print(abl_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Hyperparameter search (4-fold TimeSeriesSplit CV on TRAIN only)
    # ------------------------------------------------------------------
    tscv = TimeSeriesSplit(n_splits=C.N_TSCV_SPLITS)

    def run_gs(name, estimator, grid):
        gs = GridSearchCV(
            estimator, grid, cv=tscv,
            scoring="neg_mean_absolute_percentage_error",
            n_jobs=1, refit=True, return_train_score=False
        )
        t0 = time.perf_counter()
        gs.fit(Xf(train), yf(train))
        elapsed = time.perf_counter() - t0
        res = pd.DataFrame(gs.cv_results_)
        keep = [c for c in res.columns if c.startswith("param_")] + [
            "mean_test_score", "std_test_score", "rank_test_score"
        ]
        sub = res[keep].copy()
        sub["model"] = name
        sub["cv_MAPE_mean_%"] = -100 * sub["mean_test_score"]
        sub["cv_MAPE_std_%"] = 100 * sub["std_test_score"]
        return gs, sub.sort_values("rank_test_score"), elapsed

    gs_r_w2, df_r_w2, t_r_w2 = run_gs(
        "Ridge W2 (log)", M.ridge_model(use_interactions=True),
        {"regressor__reg__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    )
    gs_r_w3, df_r_w3, t_r_w3 = run_gs(
        "Ridge+ W3 (log + inv_dist)", M.ridge_model(use_interactions=True, use_inv_dist=True),
        {"regressor__reg__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    )
    gs_rf, df_rf, t_rf = run_gs(
        "Random Forest (log)", M.rf_model(use_interactions=False, use_inv_dist=True),
        {"regressor__reg__n_estimators": [200],
         "regressor__reg__max_depth": [10, 16, None],
         "regressor__reg__min_samples_leaf": [2, 5, 10]}
    )
    gs_gbm, df_gbm, t_gbm = run_gs(
        "GBM (log)", M.gbm_model(use_interactions=True, use_inv_dist=True),
        {"regressor__reg__learning_rate": [0.03, 0.1],
         "regressor__reg__max_iter": [200, 400],
         "regressor__reg__max_depth": [3, 6],
         "regressor__reg__min_samples_leaf": [20, 50]}
    )
    gs_hyb, df_hyb, t_hyb = run_gs(
        "Hybrid Ridge+GBM (log)", M.hybrid_model(use_interactions=True, use_inv_dist=True),
        {"alpha": [0.01, 0.1, 1.0],
         "learning_rate": [0.03, 0.05],
         "max_depth": [3, 4],
         "min_samples_leaf": [25, 45]}
    )

    cv_all = pd.concat([df_r_w2, df_r_w3, df_rf, df_gbm, df_hyb], ignore_index=True)
    cv_all.to_csv(C.RES_DIR / "final_cv_search_all.csv", index=False)

    cv_summary = []
    for label, gs, df_s, el in [
        ("Ridge W2 (log)", gs_r_w2, df_r_w2, t_r_w2),
        ("Ridge+ W3 (log + inv_dist)", gs_r_w3, df_r_w3, t_r_w3),
        ("Random Forest (log)", gs_rf, df_rf, t_rf),
        ("GBM (log)", gs_gbm, df_gbm, t_gbm),
        ("Hybrid Ridge+GBM (log)", gs_hyb, df_hyb, t_hyb),
    ]:
        top = df_s.iloc[0]
        cv_summary.append({
            "model": label,
            "best_params": json.dumps(gs.best_params_),
            "cv_MAPE_mean_%": round(float(top["cv_MAPE_mean_%"]), 3),
            "cv_MAPE_std_%": round(float(top["cv_MAPE_std_%"]), 3),
            "grid_search_s": round(el, 2),
        })
    cv_sum_df = pd.DataFrame(cv_summary)
    cv_sum_df.to_csv(C.RES_DIR / "final_cv_summary.csv", index=False)
    print("\n--- 4-Fold TimeSeriesSplit CV Summary (Train only) ---")
    print(cv_sum_df[["model", "cv_MAPE_mean_%", "cv_MAPE_std_%", "grid_search_s"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Build locked model registry (still fitted on TRAIN only!)
    #    Pre-registered selection rule checked on VALIDATION before TEST.
    # ------------------------------------------------------------------
    model_specs = {
        "B1 Flat PKR/km": M.FlatPerKm(),
        "B2 Per-vehicle PKR/km": M.VehiclePerKm(),
        "H1 Distance-only Ridge": M.distance_only_model(alpha=0.1),
        "Ridge W2 (log)": clone(gs_r_w2.best_estimator_),
        "Ridge+ W3 (log)": clone(gs_r_w3.best_estimator_),
        "Random Forest (log)": clone(gs_rf.best_estimator_),
        "GBM (log)": clone(gs_gbm.best_estimator_),
        "Hybrid Ridge+GBM": clone(gs_hyb.best_estimator_),
    }

    fitted, val_preds, fit_times, infer_ms = {}, {}, {}, {}
    val_rows = []
    for name, est in model_specs.items():
        t0 = time.perf_counter()
        est.fit(Xf(train), yf(train))
        ft = time.perf_counter() - t0
        t1 = time.perf_counter()
        pv = est.predict(Xf(val))
        pt = time.perf_counter() - t1
        fitted[name] = est
        val_preds[name] = pv
        fit_times[name] = ft
        infer_ms[name] = 1e6 * pt / len(val)
        m = E.metrics(yf(val), pv)
        val_rows.append({"model": name, **m, "fit_s": ft, "pred_ms_per_1k": infer_ms[name]})
    val_df = pd.DataFrame(val_rows)
    b1_val_rmse = val_df.loc[val_df.model == "B1 Flat PKR/km", "RMSE_PKR"].values[0]
    val_df["RMSE_cut_vs_B1_%"] = 100 * (1 - val_df["RMSE_PKR"] / b1_val_rmse)
    val_df.round(3).to_csv(C.RES_DIR / "final_validation_results.csv", index=False)

    # Pre-registered selection rule (from Assignment 4 Trade-off 1):
    # Prefer interpretable Ridge+ W3 unless a black-box ensemble beats it by >= 1.0 pp MAPE on val.
    ridge_plus_val_mape = float(val_df.loc[val_df.model == "Ridge+ W3 (log)", "MAPE_%"].values[0])
    best_bb_row = val_df[val_df.model.isin(["Random Forest (log)", "GBM (log)", "Hybrid Ridge+GBM"])].sort_values("MAPE_%").iloc[0]
    if best_bb_row["MAPE_%"] <= ridge_plus_val_mape - 1.0:
        selected_model_name = best_bb_row["model"]
        selection_reason = (f"{selected_model_name} beat Ridge+ W3 by >= 1.0 pp on validation "
                            f"({best_bb_row['MAPE_%']:.2f}% vs {ridge_plus_val_mape:.2f}%).")
    else:
        selected_model_name = "Ridge+ W3 (log)"
        selection_reason = (
            f"Pre-registered interpretability rule: prefer Ridge+ W3 unless a black-box model "
            f"beats it by >= 1.0 pp MAPE. Best black-box on validation was {best_bb_row['model']} "
            f"({best_bb_row['MAPE_%']:.2f}% vs Ridge+ W3 {ridge_plus_val_mape:.2f}%, gap = "
            f"{ridge_plus_val_mape - best_bb_row['MAPE_%']:.2f} pp < 1.0 pp)."
        )

    manifest = {
        "locked_before_test": True,
        "selected_model": selected_model_name,
        "selection_reason": selection_reason,
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "seed": C.SEED,
        "best_params": {k: v for k, v in [(r["model"], json.loads(r["best_params"])) for r in cv_summary]},
    }
    json.dump(manifest, open(C.RES_DIR / "final_selection_manifest.json", "w"), indent=2)
    print("\n--- Selection Manifest (LOCKED BEFORE TEST) ---")
    print(f"Selected: {selected_model_name}")
    print(f"Reason:   {selection_reason}")

    # ------------------------------------------------------------------
    # 5. ONE-TIME HELD-OUT TEST EVALUATION (2025-10-01 .. 2025-11-30)
    # ------------------------------------------------------------------
    print("\n--- ONE-TIME HELD-OUT TEST EVALUATION (n = %d) ---" % len(test))
    test_preds, test_rows, test_cis = {}, [], {}
    for name, est in fitted.items():
        pt = est.predict(Xf(test))
        test_preds[name] = pt
        ci = E.bootstrap_ci(yf(test), pt, n_boot=2000, seed=C.SEED)
        test_cis[name] = ci
        row = {
            "model": name,
            "MAPE_%": ci["MAPE_%"]["point"],
            "MAPE_ci_low": ci["MAPE_%"]["ci_low"],
            "MAPE_ci_high": ci["MAPE_%"]["ci_high"],
            "MdAPE_%": ci["MdAPE_%"]["point"],
            "MAE_PKR": ci["MAE_PKR"]["point"],
            "RMSE_PKR": ci["RMSE_PKR"]["point"],
            "RMSE_ci_low": ci["RMSE_PKR"]["ci_low"],
            "RMSE_ci_high": ci["RMSE_PKR"]["ci_high"],
            "R2": ci["R2"]["point"],
            "Within15_%": ci["Within15_%"]["point"],
            "Within15_ci_low": ci["Within15_%"]["ci_low"],
            "Within15_ci_high": ci["Within15_%"]["ci_high"],
            "Bias_%": ci["Bias_%"]["point"],
            "Bias_ci_low": ci["Bias_%"]["ci_low"],
            "Bias_ci_high": ci["Bias_%"]["ci_high"],
            "fit_s": fit_times[name],
            "pred_ms_per_1k": infer_ms[name],
        }
        test_rows.append(row)

    test_df = pd.DataFrame(test_rows)
    b1_test_rmse = float(test_df.loc[test_df.model == "B1 Flat PKR/km", "RMSE_PKR"].values[0])
    test_df["RMSE_cut_vs_B1_%"] = 100 * (1 - test_df["RMSE_PKR"] / b1_test_rmse)
    test_df.round(3).to_csv(C.RES_DIR / "final_test_results.csv", index=False)
    json.dump(test_cis, open(C.RES_DIR / "final_test_bootstrap_cis.json", "w"), indent=2)
    print(test_df[["model", "MAPE_%", "MAPE_ci_low", "MAPE_ci_high", "RMSE_PKR",
                   "R2", "Within15_%", "Bias_%", "RMSE_cut_vs_B1_%"]].round(2).to_string(index=False))

    # Paired significance tests vs Selected Model (Ridge+ W3)
    ref_pred = test_preds[selected_model_name]
    sig_rows = []
    for name, pt in test_preds.items():
        if name == selected_model_name:
            continue
        pc = E.paired_comparison(yf(test), ref_pred, pt, n_boot=2000, seed=C.SEED)
        sig_rows.append({"comparison": f"{name} vs {selected_model_name}", "other_model": name, **pc})
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(C.RES_DIR / "final_significance_tests.csv", index=False)
    print("\n--- Paired Significance Tests vs %s (Test) ---" % selected_model_name)
    print(sig_df[["other_model", "delta_MAPE_pp", "delta_MAPE_ci_low", "delta_MAPE_ci_high",
                  "wilcoxon_p", "significant_0.05"]].round(4).to_string(index=False))

    # Group-wise fairness (SC3) on HELD-OUT TEST with 95% bootstrap CIs
    grp_frames = []
    for name in ["B1 Flat PKR/km", "B2 Per-vehicle PKR/km", "Ridge W2 (log)",
                 "Ridge+ W3 (log)", "Random Forest (log)", "GBM (log)", "Hybrid Ridge+GBM"]:
        for dim in ["vehicle_type", "distance_band", "weight_band"]:
            gdf = E.group_mape_with_ci(test, test_preds[name], dim, n_boot=1000, seed=C.SEED)
            gdf["model"] = name
            grp_frames.append(gdf)
    grp_test_df = pd.concat(grp_frames, ignore_index=True)
    grp_test_df.round(2).to_csv(C.RES_DIR / "final_test_group_mape_ci.csv", index=False)

    # Gap table (SC3) on test (for groups with n >= 10, AND report exact max-min)
    gap_test = (
        grp_test_df[grp_test_df["n"] >= 10]
        .groupby(["model", "dimension"])["MAPE_%"]
        .agg(lambda s: s.max() - s.min())
        .unstack()
        .round(2)
    )
    gap_test["max_gap_pp"] = gap_test.max(axis=1)
    gap_test.to_csv(C.RES_DIR / "final_test_group_gap_sc3.csv")
    print("\n--- SC3 Group MAPE Gap on Test (pp, n >= 10) ---")
    print(gap_test.to_string())

    # Imputed-weight subgroup check on test
    w_miss_test = test["weight_kg"].isna()
    wm_rows = []
    for flag in [False, True]:
        mask = (w_miss_test == flag).to_numpy()
        if mask.sum() > 0:
            ape = 100 * np.abs(ref_pred[mask] - yf(test).to_numpy()[mask]) / yf(test).to_numpy()[mask]
            wm_rows.append({"weight_missing": bool(flag), "n": int(mask.sum()), "MAPE_%": round(float(ape.mean()), 2)})
    pd.DataFrame(wm_rows).to_csv(C.RES_DIR / "final_test_weight_missing.csv", index=False)

    # Worst-case errors on Test (selected model)
    err_test = test.copy()
    err_test["pred"] = ref_pred.round(0)
    err_test["ape_%"] = 100 * np.abs(ref_pred - test["fare"]) / test["fare"]
    err_test["signed_%"] = 100 * (ref_pred - test["fare"]) / test["fare"]
    worst_test = err_test.sort_values("ape_%", ascending=False).head(8)[
        ["trip_id", "date", "vehicle_type", "distance_km", "weight_kg", "fare", "pred", "ape_%", "signed_%"]
    ].copy()
    worst_test["date"] = worst_test["date"].dt.strftime("%Y-%m-%d")
    worst_test.round(1).to_csv(C.RES_DIR / "final_test_worst_cases.csv", index=False)

    # Monthly price-drift analysis across Val (Jul-Sep) + Test (Oct-Nov)
    val_plus_test = pd.concat([val, test], ignore_index=True)
    drift_rows = []
    for name in ["Ridge W2 (log)", "Ridge+ W3 (log)", "Random Forest (log)", "GBM (log)", "Hybrid Ridge+GBM"]:
        p_vt = np.concatenate([val_preds[name], test_preds[name]])
        tmp = val_plus_test[["date", "fare"]].copy()
        tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
        tmp["split"] = ["Validation"] * len(val) + ["Test"] * len(test)
        tmp["signed_%"] = 100 * (p_vt - tmp["fare"]) / tmp["fare"]
        tmp["ape_%"] = np.abs(tmp["signed_%"])
        for (mth, spl), sub in tmp.groupby(["month", "split"]):
            drift_rows.append({
                "model": name, "month": mth, "split": spl, "n": int(len(sub)),
                "Bias_%": round(float(sub["signed_%"].mean()), 2),
                "MAPE_%": round(float(sub["ape_%"].mean()), 2),
            })
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(C.RES_DIR / "final_drift_by_month.csv", index=False)
    print("\n--- Monthly Bias % (Drift Check, Jul-Nov 2025) ---")
    print(drift_df.pivot(index="month", columns="model", values="Bias_%").to_string())

    # ------------------------------------------------------------------
    # 6. Explainability, Security Stress Tests & Compute/Carbon Cost
    # ------------------------------------------------------------------
    ridge_final = fitted["Ridge+ W3 (log)"]
    coef_df, intercept = EX.extract_ridge_coefficients(ridge_final)
    coef_df.round(4).to_csv(C.RES_DIR / "final_ridge_coefficients.csv", index=False)
    json.dump({"intercept_log": round(intercept, 5),
               "base_typical_fare_pkr": round(float(np.exp(intercept)), 0)},
              open(C.RES_DIR / "final_ridge_intercept.json", "w"), indent=2)

    # 3 concrete test-booking explanations (short pickup, medium 6-wheeler, heavy trailer)
    samples = []
    for label, cond in [
        ("Short Suzuki Pickup", (test.vehicle_type == "Suzuki Pickup") & (test.distance_km <= 80)),
        ("Mid 6-Wheeler Job", (test.vehicle_type == "6-Wheeler Truck") & (test.distance_km.between(150, 350))),
        ("Heavy Trailer Haul", (test.vehicle_type == "Trailer")),
    ]:
        sub = test[cond]
        if len(sub) > 0:
            row = sub.iloc[[0]]
            exp = EX.explain_single_booking(ridge_final, Xf(row))
            samples.append({
                "label": label,
                "trip_id": str(row.trip_id.values[0]),
                "date": str(row.date.dt.strftime("%Y-%m-%d").values[0]),
                "vehicle_type": str(row.vehicle_type.values[0]),
                "distance_km": float(row.distance_km.values[0]),
                "weight_kg": None if pd.isna(row.weight_kg.values[0]) else float(row.weight_kg.values[0]),
                "actual_fare_pkr": float(row.fare.values[0]),
                **exp,
            })
    json.dump(samples, open(C.RES_DIR / "final_sample_explanations.json", "w"), indent=2)

    # Permutation importance on Test for GBM and RF (for cross-model transparency)
    pi_gbm = permutation_importance(
        fitted["GBM (log)"], Xf(test), yf(test),
        scoring="neg_mean_absolute_percentage_error", n_repeats=15, random_state=C.SEED)
    pi_rf = permutation_importance(
        fitted["Random Forest (log)"], Xf(test), yf(test),
        scoring="neg_mean_absolute_percentage_error", n_repeats=15, random_state=C.SEED)
    pi_df = pd.DataFrame({
        "feature": Xf(test).columns,
        "GBM_MAPE_increase_pp": (pi_gbm.importances_mean * 100).round(2),
        "RF_MAPE_increase_pp": (pi_rf.importances_mean * 100).round(2),
    }).sort_values("GBM_MAPE_increase_pp", ascending=False)
    pi_df.to_csv(C.RES_DIR / "final_permutation_importance_test.csv", index=False)

    # Adversarial / robustness stress tests
    base_booking = pd.DataFrame([{
        "trip_id": "STRESS01", "date": pd.Timestamp("2025-11-15 10:00"),
        "origin": "Lahore", "destination": "Islamabad",
        "vehicle_type": "6-Wheeler Truck", "cargo_type": "General Goods",
        "distance_km": 300.0, "weight_kg": 6000.0,
    }])
    base_pred = float(ridge_final.predict(base_booking)[0])
    stress_cases = [
        ("Normal 6-Wheeler (300 km, 6,000 kg)", base_booking.copy()),
        ("Under-declared weight (-25%, 4,500 kg)", base_booking.assign(weight_kg=4500.0)),
        ("Under-declared weight (-50%, 3,000 kg)", base_booking.assign(weight_kg=3000.0)),
        ("Missing weight (NaN -> median impute)", base_booking.assign(weight_kg=np.nan)),
        ("Extreme short distance (5 km)", base_booking.assign(distance_km=5.0)),
        ("Extreme long distance (2,500 km)", base_booking.assign(distance_km=2500.0)),
        ("Overweight cargo (50,000 kg)", base_booking.assign(weight_kg=50000.0)),
        ("Unseen vehicle class ('Rickshaw')", base_booking.assign(vehicle_type="Rickshaw")),
    ]
    stress_rows = []
    for label, s_df in stress_cases:
        p_val = float(ridge_final.predict(s_df)[0])
        warns = EX.validate_booking_input(
            float(s_df.distance_km.values[0]),
            float(s_df.weight_kg.values[0]) if pd.notna(s_df.weight_kg.values[0]) else np.nan,
            str(s_df.vehicle_type.values[0]),
            F.VEHICLES,
        )
        stress_rows.append({
            "scenario": label,
            "pred_fare_PKR": round(p_val, 0),
            "pct_change_vs_base": round(100 * (p_val - base_pred) / base_pred, 1),
            "guardrail_triggered": len(warns) > 0,
            "guardrail_note": "; ".join(warns) if warns else "Pass",
        })
    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(C.RES_DIR / "final_stress_tests.csv", index=False)

    # Save final evaluation model artifact (for CLI / Streamlit demo)
    artifact = {
        "model": ridge_final,
        "model_name": selected_model_name,
        "known_vehicles": F.VEHICLES,
        "trained_through": str(train.date.max().date()),
        "test_mape_pct": round(float(test_cis[selected_model_name]["MAPE_%"]["point"]), 2),
        "test_rmse_pkr": round(float(test_cis[selected_model_name]["RMSE_PKR"]["point"]), 0),
        "seed": C.SEED,
    }
    joblib.dump(artifact, MODEL_DIR / "loadway_final_model.joblib")

    # Also test Assignment 3 Hypotheses H1, H2, H3 formally on Held-Out Test
    h1_b1 = float(test_df.loc[test_df.model == "B1 Flat PKR/km", "MAPE_%"].values[0])
    h1_donly = float(test_df.loc[test_df.model == "H1 Distance-only Ridge", "MAPE_%"].values[0])
    h2_full = float(test_df.loc[test_df.model == "Ridge+ W3 (log)", "MAPE_%"].values[0])
    h2_cargo_diff = float(abl_df.loc[abl_df.feature_set == "Core + cargo_type", "Ridge_val_MAPE_%"].values[0] -
                          abl_df.loc[abl_df.feature_set == "Core (no interactions)", "Ridge_val_MAPE_%"].values[0])
    h3_gap = float(gap_test.loc[selected_model_name, "max_gap_pp"])
    hyp = {
        "H1": {
            "B1_flat_test_MAPE_%": round(h1_b1, 2),
            "Distance_only_Ridge_test_MAPE_%": round(h1_donly, 2),
            "Ridge_plus_test_MAPE_%": round(h2_full, 2),
            "weight_perm_imp_pp": float(pi_df.loc[pi_df.feature == "weight_kg", "GBM_MAPE_increase_pp"].values[0]),
            "dist_perm_imp_pp": float(pi_df.loc[pi_df.feature == "distance_km", "GBM_MAPE_increase_pp"].values[0]),
        },
        "H2": {
            "reduction_from_distance_only_to_full_%": round(100 * (1 - h2_full / h1_donly), 1),
            "cargo_type_val_MAPE_delta_pp": round(h2_cargo_diff, 2),
        },
        "H3": {
            "selected_model_max_group_gap_pp": round(h3_gap, 2),
            "sc3_limit_pp": 10.0,
        },
    }
    json.dump(hyp, open(C.RES_DIR / "final_hypotheses_check.json", "w"), indent=2)

    # ------------------------------------------------------------------
    # 7. Figures 8-13 (high DPI, publication quality)
    # ------------------------------------------------------------------
    make_figures(test, test_df, test_preds, sig_df, grp_test_df, drift_df,
                 coef_df, samples, selected_model_name)

    total_s = time.perf_counter() - t_pipeline_start
    # Transparent analytical compute / CO2 estimate (no hardware RAPL sensor on macOS)
    # Typical laptop CPU draw ~20 W active; Pakistan grid intensity ~0.40 kg CO2e / kWh
    # (Ember / IEA indicative electricity grid intensity)
    def est_co2_g(seconds, watts=20.0, kg_per_kwh=0.40):
        kwh = (seconds / 3600.0) * (watts / 1000.0)
        return kwh * kg_per_kwh * 1000.0

    compute_info = {
        "full_pipeline_wall_s": round(total_s, 2),
        "selected_model_fit_s": round(fit_times[selected_model_name], 4),
        "selected_model_pred_ms_per_1k": round(infer_ms[selected_model_name], 2),
        "assumed_cpu_power_w": 20.0,
        "assumed_grid_kg_co2_per_kwh": 0.40,
        "est_full_pipeline_energy_wh": round((total_s / 3600.0) * 20.0, 4),
        "est_full_pipeline_co2_g": round(est_co2_g(total_s), 4),
        "est_retrain_selected_co2_g": round(est_co2_g(fit_times[selected_model_name]), 6),
        "est_1m_predictions_co2_g": round(est_co2_g(infer_ms[selected_model_name]), 4),
        "note": "Analytical estimate (laptop TDP 20 W, indicative Pakistan grid factor 0.40 kg CO2e/kWh); hardware power sensors not available.",
    }
    json.dump(compute_info, open(C.RES_DIR / "final_compute_cost.json", "w"), indent=2)
    print(f"\nPipeline complete in {total_s:.1f}s | Est. full-run CO2e: {compute_info['est_full_pipeline_co2_g']:.4f} g")
    print(f"Saved model artifact: {MODEL_DIR / 'loadway_final_model.joblib'}")


def make_figures(test, test_df, test_preds, sig_df, grp_test_df, drift_df,
                 coef_df, samples, selected_name):
    short = {
        "B1 Flat PKR/km": "B1 Flat\nPKR/km",
        "B2 Per-vehicle PKR/km": "B2 Per-veh\nPKR/km",
        "H1 Distance-only Ridge": "H1 Dist.\nonly",
        "Ridge W2 (log)": "Ridge\n(W2)",
        "Ridge+ W3 (log)": "Ridge+\n(W3)*",
        "Random Forest (log)": "Random\nForest",
        "GBM (log)": "GBM\n(log)",
        "Hybrid Ridge+GBM": "Hybrid\nR+GBM",
    }
    short_line = {k: v.replace("\n", " ") for k, v in short.items()}

    # --- Fig 8: Held-out Test Comparison with 95% Bootstrap CIs ---
    order = test_df["model"].tolist()
    colors = [
        PAL["slate"], PAL["slate"], "#94A3B8",
        PAL["navy"], PAL["teal"], PAL["purple"], PAL["amber"], PAL["coral"]
    ]
    x = np.arange(len(order))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

    y_m = test_df["MAPE_%"].to_numpy()
    err_m = np.vstack([y_m - test_df["MAPE_ci_low"].to_numpy(),
                       test_df["MAPE_ci_high"].to_numpy() - y_m])
    bars = ax[0].bar(x, y_m, color=colors, edgecolor="white", linewidth=0.7, zorder=3)
    ax[0].errorbar(x, y_m, yerr=err_m, fmt="none", ecolor="#1E293B", elinewidth=1.2, capsize=3, zorder=4)
    ax[0].axhline(15, color="#DC2626", ls="--", lw=1.3, label="SC1 target (15%)", zorder=2)
    for xi, yi, hi in zip(x, y_m, test_df["MAPE_ci_high"].to_numpy()):
        ax[0].text(xi, hi + 1.1, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax[0].set_xticks(x); ax[0].set_xticklabels([short[n] for n in order], fontsize=7.5)
    ax[0].set_ylabel("MAPE (%)"); ax[0].set_title("Held-Out Test MAPE (%) with 95% Bootstrap CI", fontweight="bold")
    ax[0].set_ylim(0, max(test_df["MAPE_ci_high"]) * 1.18); ax[0].legend(fontsize=8)

    b1_r = float(test_df.loc[test_df.model == "B1 Flat PKR/km", "RMSE_PKR"].values[0])
    y_r = test_df["RMSE_PKR"].to_numpy()
    err_r = np.vstack([y_r - test_df["RMSE_ci_low"].to_numpy(),
                       test_df["RMSE_ci_high"].to_numpy() - y_r])
    ax[1].bar(x, y_r, color=colors, edgecolor="white", linewidth=0.7, zorder=3)
    ax[1].errorbar(x, y_r, yerr=err_r, fmt="none", ecolor="#1E293B", elinewidth=1.2, capsize=3, zorder=4)
    ax[1].axhline(0.8 * b1_r, color="#DC2626", ls="--", lw=1.3,
                  label=f"SC2 target (-20% vs B1: PKR {0.8*b1_r:,.0f})", zorder=2)
    for xi, yi, hi in zip(x, y_r, test_df["RMSE_ci_high"].to_numpy()):
        ax[1].text(xi, hi + 350, f"{yi:,.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax[1].set_xticks(x); ax[1].set_xticklabels([short[n] for n in order], fontsize=7.5)
    ax[1].set_ylabel("RMSE (PKR)"); ax[1].set_title("Held-Out Test RMSE (PKR) with 95% Bootstrap CI", fontweight="bold")
    ax[1].set_ylim(0, max(test_df["RMSE_ci_high"]) * 1.18); ax[1].legend(fontsize=8)

    fig.suptitle("Held-Out Test Evaluation (n = 267, Oct–Nov 2025) | * = Selected Final Model", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig8_final_test_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Fig 9: Paired Bootstrap Difference vs Selected Model (ML Candidates) ---
    ml_sig = sig_df[sig_df.other_model.isin(["Ridge W2 (log)", "Random Forest (log)", "GBM (log)", "Hybrid Ridge+GBM"])].copy()
    ml_sig = ml_sig.sort_values("delta_MAPE_pp")
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.6))
    yy = np.arange(len(ml_sig))

    d_m = ml_sig["delta_MAPE_pp"].to_numpy()
    e_m = np.vstack([d_m - ml_sig["delta_MAPE_ci_low"].to_numpy(),
                     ml_sig["delta_MAPE_ci_high"].to_numpy() - d_m])
    ax[0].axvline(0, color="#DC2626", ls="--", lw=1.2)
    ax[0].axvspan(-0.5, 0.5, color="#E2E8F0", alpha=0.5, label="±0.5 pp practical zone")
    ax[0].errorbar(d_m, yy, xerr=e_m, fmt="o", color=PAL["navy"], ecolor=PAL["teal"],
                   markersize=7, elinewidth=2.0, capsize=4)
    for i, r in enumerate(ml_sig.itertuples()):
        lbl = f"{r.delta_MAPE_pp:+.2f} pp (p={r.wilcoxon_p:.3f})"
        ax[0].text(r.delta_MAPE_ci_high + 0.08, i, lbl, va="center", fontsize=7.6)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([short_line[m] for m in ml_sig.other_model], fontsize=8.5)
    ax[0].set_xlabel("ΔMAPE (pp): Other − Ridge+ W3  (left = better than Ridge+)")
    ax[0].set_title("Paired Bootstrap ΔMAPE vs Ridge+ W3", fontweight="bold")
    ax[0].set_xlim(min(ml_sig.delta_MAPE_ci_low.min() - 0.3, -1.0), ml_sig.delta_MAPE_ci_high.max() + 1.4)
    ax[0].legend(fontsize=7.5, loc="lower right")

    d_r = ml_sig["delta_RMSE_PKR"].to_numpy()
    e_r = np.vstack([d_r - ml_sig["delta_RMSE_ci_low"].to_numpy(),
                     ml_sig["delta_RMSE_ci_high"].to_numpy() - d_r])
    ax[1].axvline(0, color="#DC2626", ls="--", lw=1.2)
    ax[1].errorbar(d_r, yy, xerr=e_r, fmt="s", color=PAL["amber"], ecolor=PAL["coral"],
                   markersize=7, elinewidth=2.0, capsize=4)
    for i, r in enumerate(ml_sig.itertuples()):
        ax[1].text(r.delta_RMSE_ci_high + 80, i, f"{r.delta_RMSE_PKR:+,.0f} PKR", va="center", fontsize=7.6)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([short_line[m] for m in ml_sig.other_model], fontsize=8.5)
    ax[1].set_xlabel("ΔRMSE (PKR): Other − Ridge+ W3  (left = better than Ridge+)")
    ax[1].set_title("Paired Bootstrap ΔRMSE vs Ridge+ W3", fontweight="bold")
    ax[1].set_xlim(ml_sig.delta_RMSE_ci_low.min() - 400, ml_sig.delta_RMSE_ci_high.max() + 1000)

    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig9_bootstrap_diffs.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Fig 10: Group-wise Fairness (SC3) with 95% Bootstrap CIs (Selected Model) ---
    gsel = grp_test_df[grp_test_df.model == selected_name].copy()
    dims = [("vehicle_type", "Vehicle Type"), ("distance_band", "Distance Band"), ("weight_band", "Weight Band")]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), sharey=True)
    for ax, (dkey, dtitle) in zip(axes, dims):
        sub = gsel[gsel.dimension == dkey].copy().reset_index(drop=True)
        yp = np.arange(len(sub))
        vals = sub["MAPE_%"].to_numpy()
        errs = np.vstack([vals - sub["ci_low"].to_numpy(), sub["ci_high"].to_numpy() - vals])
        bcols = [PAL["amber"] if sg else PAL["teal"] for sg in sub["small_group"]]
        ax.barh(yp, vals, color=bcols, alpha=0.9, edgecolor="white")
        ax.errorbar(vals, yp, xerr=errs, fmt="none", ecolor="#1E293B", elinewidth=1.1, capsize=3)
        ax.axvline(float(test_df.loc[test_df.model == selected_name, "MAPE_%"].values[0]),
                   color=PAL["navy"], ls="--", lw=1.1, label="Overall test MAPE")
        ax.set_yticks(yp)
        ax.set_yticklabels([f"{r.group} (n={r.n})" for r in sub.itertuples()], fontsize=8.2)
        for i, r in enumerate(sub.itertuples()):
            ax.text(r.ci_high + 0.25, i, f"{r.MAPE_:.1f}%" if hasattr(r, "MAPE_") else f"{vals[i]:.1f}%",
                    va="center", fontsize=7.6)
        ax.set_xlabel("Test MAPE (%)")
        ax.set_title(dtitle, fontweight="bold")
        ax.set_xlim(0, max(gsel["ci_high"].max() * 1.25, 12.0))
    axes[0].legend(fontsize=7.5, loc="lower right")
    # Small-group legend patch
    from matplotlib.patches import Patch
    axes[2].legend(handles=[
        Patch(facecolor=PAL["teal"], label="n ≥ 50"),
        Patch(facecolor=PAL["amber"], label="n < 50 (wide CI)"),
    ], fontsize=7.5, loc="lower right")
    fig.suptitle(f"Fairness Audit (SC3): {selected_name} Held-Out Test MAPE by Group (95% Bootstrap CI)",
                 fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig10_fairness_ci.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Fig 11: Monthly Price-Drift Bias % (Jul-Nov 2025) ---
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    m_order = ["2025-07", "2025-08", "2025-09", "2025-10", "2025-11"]
    styles = {
        "Ridge W2 (log)": (PAL["navy"], "--", "o"),
        "Ridge+ W3 (log)": (PAL["teal"], "-", "s"),
        "Hybrid Ridge+GBM": (PAL["coral"], "-.", "^"),
        "GBM (log)": (PAL["amber"], "-", "D"),
        "Random Forest (log)": (PAL["purple"], ":", "v"),
    }
    ax.axvspan(2.5, 4.4, color="#FEF3C7", alpha=0.45, label="Held-out test window")
    ax.axhline(0, color="#1E293B", lw=1.0, ls="-")
    for mname, (col, ls, mk) in styles.items():
        sub = drift_df[drift_df.model == mname].set_index("month").reindex(m_order)
        ax.plot(range(len(m_order)), sub["Bias_%"], label=short_line[mname],
                color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6)
    ax.axvline(2.5, color="#92400E", ls="--", lw=1.1)
    ax.set_xticks(range(len(m_order)))
    ax.set_xticklabels(["Jul 2025\n(Val)", "Aug 2025\n(Val)", "Sep 2025\n(Val)",
                        "Oct 2025\n(Test)", "Nov 2025\n(Test)"], fontsize=8.8)
    ax.set_ylabel("Mean Signed Error / Bias (%)\n(< 0 = underprices drivers)")
    ax.set_title("Monthly Price-Drift Tracking: Linear Trend Extrapolation vs Tree Ensembles",
                 fontweight="bold")
    ax.legend(ncol=3, fontsize=7.8, loc="lower left")
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig11_drift_by_month.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Fig 12: Explainability — Top Standardized Coefficients + Sample Breakdown ---
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.4))
    topc = coef_df.head(14).iloc[::-1]
    ccols = [PAL["teal"] if v >= 0 else PAL["coral"] for v in topc["coef_log_std"]]
    ax[0].barh(range(len(topc)), topc["coef_log_std"], color=ccols, edgecolor="white")
    ax[0].axvline(0, color="#1E293B", lw=0.9)
    ax[0].set_yticks(range(len(topc)))
    ax[0].set_yticklabels(topc["feature"], fontsize=8.0)
    ax[0].set_xlabel("Standardized log(fare) coefficient (β)")
    ax[0].set_title("Top 14 Ridge+ W3 Coefficients (Exact Global Effects)", fontweight="bold")

    # Right panel: sample booking multiplicative breakdown (% vs typical booking)
    s_ex = samples[1] if len(samples) > 1 else samples[0]
    bdf = pd.DataFrame(s_ex["breakdown"])
    bcols = [PAL["navy"] if v >= 0 else PAL["amber"] for v in bdf["log_contrib"]]
    ax[1].barh(range(len(bdf)), bdf["pct_vs_typical"], color=bcols, edgecolor="white")
    ax[1].axvline(0, color="#1E293B", lw=0.9)
    ax[1].set_yticks(range(len(bdf)))
    ax[1].set_yticklabels(bdf["factor"], fontsize=8.5)
    for i, r in enumerate(bdf.itertuples()):
        offset = 1.5 if r.pct_vs_typical >= 0 else -1.5
        ha = "left" if r.pct_vs_typical >= 0 else "right"
        ax[1].text(r.pct_vs_typical + offset, i, f"{r.multiplier:.2f}× ({r.pct_vs_typical:+.1f}%)",
                   va="center", ha=ha, fontsize=7.8, fontweight="bold")
    ax[1].set_xlabel("Price effect vs typical booking (%)")
    wt_txt = f"{s_ex['weight_kg']:,.0f} kg" if s_ex['weight_kg'] is not None else "missing (imputed)"
    ax[1].set_title(
        f"Example Explanation: {s_ex['trip_id']} ({s_ex['vehicle_type']}, "
        f"{s_ex['distance_km']:.0f} km, {wt_txt})\n"
        f"Predicted: PKR {s_ex['predicted_fare_pkr']:,.0f} | Actual: PKR {s_ex['actual_fare_pkr']:,.0f}",
        fontweight="bold", fontsize=9.2
    )
    ax[1].set_xlim(min(bdf["pct_vs_typical"].min() - 25, -45), max(bdf["pct_vs_typical"].max() + 30, 50))
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig12_explainability.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Fig 13: Held-Out Test Residuals, Short-Trip Fix & Acceptance-Band CDF ---
    y_t = test["fare"].to_numpy()
    p_sel = test_preds[selected_name]
    p_w2 = test_preds["Ridge W2 (log)"]
    p_b1 = test_preds["B1 Flat PKR/km"]
    p_b2 = test_preds["B2 Per-vehicle PKR/km"]

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax[0].scatter(y_t, p_sel, s=16, alpha=0.65, color=PAL["teal"], edgecolors="none")
    lim = [0, y_t.max() * 1.06]
    ax[0].plot(lim, lim, "r--", lw=1.2, label="Perfect prediction")
    ax[0].set_xlabel("Actual fare (PKR)"); ax[0].set_ylabel("Predicted fare (PKR)")
    ax[0].set_title("Ridge+ W3: Predicted vs Actual (Test)", fontweight="bold"); ax[0].legend(fontsize=8)

    # Short-trip residual zoom (0..250 km) comparing Ridge W2 vs Ridge+ W3
    d_t = test["distance_km"].to_numpy()
    ax[1].scatter(d_t, 100 * (p_w2 - y_t) / y_t, s=14, alpha=0.5, color=PAL["amber"], label="Ridge W2")
    ax[1].scatter(d_t, 100 * (p_sel - y_t) / y_t, s=14, alpha=0.65, color=PAL["teal"], label="Ridge+ W3")
    ax[1].axhline(0, color="#1E293B", lw=0.9)
    ax[1].axhspan(-15, 15, color="#DCFCE7", alpha=0.35, label="±15% band")
    ax[1].set_xlim(0, 350); ax[1].set_ylim(-35, 35)
    ax[1].set_xlabel("Distance (km, zoomed 0–350 km)"); ax[1].set_ylabel("Signed Error (% of actual)")
    ax[1].set_title("Short-Trip Residual Check: W2 vs W3", fontweight="bold"); ax[1].legend(fontsize=7.5)

    # Empirical CDF of APE (% of trips within X% error)
    for lbl, pred, col, ls in [
        ("B1 Flat PKR/km", p_b1, PAL["slate"], ":"),
        ("B2 Per-vehicle", p_b2, PAL["amber"], "--"),
        ("Ridge W2", p_w2, PAL["navy"], "-."),
        ("Ridge+ W3 (final)", p_sel, PAL["teal"], "-"),
    ]:
        apes = np.sort(100 * np.abs(pred - y_t) / y_t)
        cdf = np.arange(1, len(apes) + 1) / len(apes) * 100
        ax[2].plot(apes, cdf, label=lbl, color=col, linestyle=ls, lw=2.0)
    ax[2].axvline(15, color="#DC2626", ls="--", lw=1.1, label="15% band")
    ax[2].set_xlim(0, 50); ax[2].set_ylim(0, 102)
    ax[2].set_xlabel("Absolute Percentage Error (%)"); ax[2].set_ylabel("Share of test bookings (%)")
    ax[2].set_title("Empirical CDF of Booking Error (Test)", fontweight="bold"); ax[2].legend(fontsize=7.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig13_residuals_test.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()

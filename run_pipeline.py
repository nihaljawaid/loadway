"""LOADWAY fare prediction - end-to-end pipeline for Assignment 4.

Usage:  python run_pipeline.py
Outputs: reports/results/*.csv|json and reports/figures/*.png
The TEST split is created but never scored here (it is reserved for the final submission).
"""
import json, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from src import config as C, data_prep as D, models as M, evaluate as E

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
C.FIG_DIR.mkdir(parents=True, exist_ok=True); C.RES_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(C.SEED)
Xf = lambda d: d.drop(columns=["fare"]); yf = lambda d: d["fare"]

# ---- 1. data -----------------------------------------------------------------
raw = D.load_raw(); df = D.clean(raw); train, val, test = D.time_split(df)
split = pd.DataFrame({"split": ["train", "validation", "test (held out)"],
    "from": [train.date.min(), val.date.min(), test.date.min()],
    "to": [train.date.max(), val.date.max(), test.date.max()],
    "rows": [len(train), len(val), len(test)]})
split["from"] = split["from"].dt.strftime("%Y-%m-%d"); split["to"] = split["to"].dt.strftime("%Y-%m-%d")
split.to_csv(C.RES_DIR / "split_summary.csv", index=False); print(split)
print("weight missing in train/val:", int(train.weight_kg.isna().sum()), int(val.weight_kg.isna().sum()))

FINAL_FB = dict(use_interactions=True)   # feature set chosen from the ablation below

# ---- 2. data-treatment experiments (validation MAPE) ----------------------------
rows = []
for name, mk in [("Ridge", M.ridge_model), ("GBM", M.gbm_model)]:
    m = mk(**FINAL_FB).fit(Xf(train), yf(train))
    rows.append((name, "Keep outliers (chosen)", E.metrics(yf(val), m.predict(Xf(val)))["MAPE_%"]))
    cap = train.copy(); cap["fare"] = cap["fare"].clip(upper=cap["fare"].quantile(.99))
    m = mk(**FINAL_FB).fit(Xf(cap), yf(cap))
    rows.append((name, "Cap train fare at 99th percentile", E.metrics(yf(val), m.predict(Xf(val)))["MAPE_%"]))
    d2 = train.dropna(subset=["weight_kg"])
    m = mk(**FINAL_FB).fit(Xf(d2), yf(d2))
    rows.append((name, "Drop rows with missing weight", E.metrics(yf(val), m.predict(Xf(val)))["MAPE_%"]))
pd.DataFrame(rows, columns=["model", "treatment", "val_MAPE_%"]).round(2).to_csv(C.RES_DIR / "treatment_experiments.csv", index=False)

# ---- 3. feature ablation ------------------------------------------------------
cfgs = {"Core: distance, weight, vehicle, logs, weight-missing flag, time trend": {},
        "Core + cargo_type": dict(use_cargo=True),
        "Core + hour / weekday / month": dict(use_time_of_day=True),
        "Core + origin / destination": dict(use_cities=True),
        "Core + distance & weight x vehicle interactions (chosen)": dict(use_interactions=True),
        "Core minus time trend": dict(use_trend=False),
        "Core minus weight features": dict(use_weight=False)}
rows = []
for n, c in cfgs.items():
    r = {"feature set": n}
    for name, mk in [("Ridge", M.ridge_model), ("GBM", M.gbm_model)]:
        m = mk(**c).fit(Xf(train), yf(train)); r[f"{name} val MAPE %"] = E.metrics(yf(val), m.predict(Xf(val)))["MAPE_%"]
    rows.append(r)
abl = pd.DataFrame(rows).round(2); abl.to_csv(C.RES_DIR / "feature_ablation.csv", index=False); print(abl)

# ---- 4. tuning (time-series CV on TRAIN only) ------------------------------------
tscv = TimeSeriesSplit(n_splits=C.N_TSCV_SPLITS)
def tune(model, grid):
    gs = GridSearchCV(model, grid, cv=tscv, scoring="neg_mean_absolute_percentage_error", n_jobs=1, refit=True)
    gs.fit(Xf(train), yf(train)); return gs
gs_r = tune(M.ridge_model(**FINAL_FB), {"regressor__reg__alpha": [0.001, 0.01, 0.1, 1, 10, 100]})
gs_g = tune(M.gbm_model(**FINAL_FB), {"regressor__reg__learning_rate": [0.03, 0.1],
    "regressor__reg__max_iter": [200, 400], "regressor__reg__max_depth": [3, 6],
    "regressor__reg__min_samples_leaf": [20, 50]})
tuning = {"Ridge": {"best_params": gs_r.best_params_, "cv_MAPE_%": -100 * gs_r.best_score_},
          "GBM": {"best_params": gs_g.best_params_, "cv_MAPE_%": -100 * gs_g.best_score_}}
json.dump(tuning, open(C.RES_DIR / "tuning.json", "w"), indent=2, default=str); print(tuning)

# ---- 5. final models + validation results ----------------------------------------
models = {"B1 Flat PKR/km (current practice)": M.FlatPerKm(),
          "B2 Per-vehicle PKR/km rule": M.VehiclePerKm(),
          "Ridge (log target)": gs_r.best_estimator_,
          "Gradient boosting (log target)": gs_g.best_estimator_}
from sklearn.base import clone
preds, res = {}, []
for n, m in models.items():
    simple = isinstance(m, (M.FlatPerKm, M.VehiclePerKm))
    # fresh fit on the training split, timed, so training cost is comparable across models
    mm = m if simple else clone(m)
    t = time.perf_counter(); mm.fit(Xf(train), yf(train)); fit_s = time.perf_counter() - t
    t = time.perf_counter(); p = mm.predict(Xf(val)); pred_s = time.perf_counter() - t
    models[n] = mm; preds[n] = p
    res.append({"model": n, **E.metrics(yf(val), p), "fit_s": fit_s,
                "predict_ms_per_1000_rows": 1e6 * pred_s / len(val)})
resdf = pd.DataFrame(res); resdf.round(3).to_csv(C.RES_DIR / "validation_results.csv", index=False); print(resdf.round(2))

b1 = resdf.iloc[0]["RMSE_PKR"]
resdf["RMSE_reduction_vs_B1_%"] = 100 * (1 - resdf["RMSE_PKR"] / b1)
resdf.round(2).to_csv(C.RES_DIR / "validation_results.csv", index=False)

# ---- 6. group-wise error / fairness (SC3) -----------------------------------------
vdf = E.add_groups(val)
frames = []
for gcol in ["vehicle_type", "distance_band", "weight_band"]:
    for n, p in preds.items():
        g = E.group_mape(val, p, gcol).reset_index().rename(columns={gcol: "group"})
        g["dimension"], g["model"] = gcol, n; frames.append(g)
grp = pd.concat(frames); grp.round(2).to_csv(C.RES_DIR / "group_mape.csv", index=False)
gap = (grp[grp.n >= 10].groupby(["model", "dimension"])["MAPE_%"].agg(lambda s: s.max() - s.min())
       .unstack().round(2)); gap.to_csv(C.RES_DIR / "group_gap_sc3.csv"); print(gap)

# ---- 7. error analysis ---------------------------------------------------------------
best_name = "Gradient boosting (log target)"; bp = preds[best_name]
err = val.copy(); err["pred"] = bp.round(0); err["ape_%"] = 100 * np.abs(bp - val.fare) / val.fare
err["signed_%"] = 100 * (bp - val.fare) / val.fare
worst = err.sort_values("ape_%", ascending=False).head(8)[
    ["trip_id", "vehicle_type", "distance_km", "weight_kg", "fare", "pred", "ape_%"]].round(1)
worst.to_csv(C.RES_DIR / "worst_cases_gbm.csv", index=False); print(worst)
wm = err.assign(w_missing=val.weight_kg.isna()).groupby("w_missing")["ape_%"].agg(["mean", "count"])
wm.to_csv(C.RES_DIR / "error_by_weight_missing.csv"); print(wm)
# error by month on validation (does the time trend drift?)
err["month"] = err.date.dt.to_period("M").astype(str)
err.groupby("month")[["signed_%", "ape_%"]].mean().round(2).to_csv(C.RES_DIR / "error_by_month.csv")

# permutation importance (validation) and Ridge coefficients for interpretability
pi = permutation_importance(models["Gradient boosting (log target)"], Xf(val), yf(val),
        scoring="neg_mean_absolute_percentage_error", n_repeats=10, random_state=C.SEED)
imp = pd.Series(pi.importances_mean * 100, index=Xf(val).columns).sort_values(ascending=False)
imp.round(2).to_csv(C.RES_DIR / "permutation_importance_gbm.csv", header=["MAPE increase (pp) when shuffled"])
print(imp.round(2))

# ---- 8. figures ------------------------------------------------------------------------
short = {"B1 Flat PKR/km (current practice)": "B1 flat", "B2 Per-vehicle PKR/km rule": "B2 per-vehicle",
         "Ridge (log target)": "Ridge", "Gradient boosting (log target)": "GBM"}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.barplot(x=[short[n] for n in resdf.model], y=resdf["MAPE_%"], ax=ax[0], palette="Blues_d")
ax[0].axhline(15, color="r", ls="--", label="SC1 target 15%"); ax[0].set_title("Validation MAPE (%)"); ax[0].legend()
sns.barplot(x=[short[n] for n in resdf.model], y=resdf["RMSE_PKR"], ax=ax[1], palette="Greens_d")
ax[1].axhline(0.8 * b1, color="r", ls="--", label="SC2 target (-20% vs B1)"); ax[1].set_title("Validation RMSE (PKR)"); ax[1].legend()
plt.tight_layout(); plt.savefig(C.FIG_DIR / "fig5_model_comparison.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].scatter(val.fare, bp, s=10, alpha=.6); lim = [0, val.fare.max() * 1.05]
ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("Actual fare (PKR)"); ax[0].set_ylabel("Predicted fare (PKR)"); ax[0].set_title("GBM: predicted vs actual")
ax[1].scatter(val.distance_km, err["signed_%"], s=10, alpha=.6, c="C1"); ax[1].axhline(0, color="k")
ax[1].set_xlabel("Distance (km)"); ax[1].set_ylabel("Error (% of actual)"); ax[1].set_title("GBM: residuals vs distance")
for n in ["B1 Flat PKR/km (current practice)", "Ridge (log target)", best_name]:
    ax[2].scatter(val.distance_km, 100 * (preds[n] - val.fare) / val.fare, s=6, alpha=.4, label=short[n])
ax[2].set_ylim(-100, 200); ax[2].axhline(0, color="k"); ax[2].legend(); ax[2].set_xlabel("Distance (km)")
ax[2].set_title("Error vs distance, three models")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "fig6_residuals.png", dpi=150); plt.close()

gv = grp[grp.dimension == "vehicle_type"]
plt.figure(figsize=(9, 4.2)); sns.barplot(data=gv.assign(model=gv.model.map(short)), x="group", y="MAPE_%", hue="model")
plt.xticks(rotation=25); plt.title("Validation MAPE by vehicle type"); plt.xlabel(""); plt.tight_layout()
plt.savefig(C.FIG_DIR / "fig7_group_mape.png", dpi=150); plt.close()

json.dump({"n_train": len(train), "n_val": len(val), "n_test_held_out": len(test), "seed": C.SEED},
          open(C.RES_DIR / "run_info.json", "w"))
print("Done.")

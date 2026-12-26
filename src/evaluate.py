"""Step 4 - metrics, bootstrap uncertainty, paired significance tests and group evaluation."""
import numpy as np
import pandas as pd
from scipy import stats


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    ape = np.abs(err) / y
    return {
        "MAPE_%": 100 * ape.mean(),
        "MdAPE_%": 100 * np.median(ape),
        "MAE_PKR": np.abs(err).mean(),
        "RMSE_PKR": np.sqrt((err ** 2).mean()),
        "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "Within15_%": 100 * (ape <= 0.15).mean(),
        "Bias_%": 100 * (err / y).mean(),     # >0 = overpricing on average
    }


def bootstrap_ci(y, p, n_boot=2000, alpha=0.05, seed=42):
    """Non-parametric percentile bootstrap 95% CIs for all summary metrics."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = {k: np.empty(n_boot) for k in
               ["MAPE_%", "MdAPE_%", "MAE_PKR", "RMSE_PKR", "R2", "Within15_%", "Bias_%"]}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = metrics(y[idx], p[idx])
        for k in samples:
            samples[k][b] = m[k]
    lo_q, hi_q = 100 * (alpha / 2), 100 * (1 - alpha / 2)
    point = metrics(y, p)
    return {
        k: {
            "point": float(point[k]),
            "ci_low": float(np.percentile(samples[k], lo_q)),
            "ci_high": float(np.percentile(samples[k], hi_q)),
        }
        for k in samples
    }


def paired_comparison(y, p_ref, p_other, n_boot=2000, seed=42):
    """Paired bootstrap CI for (other - ref) in MAPE and RMSE + Wilcoxon test on APE."""
    y = np.asarray(y, float)
    p_ref = np.asarray(p_ref, float)
    p_other = np.asarray(p_other, float)
    ape_ref = 100 * np.abs(p_ref - y) / y
    ape_other = 100 * np.abs(p_other - y) / y
    diff_ape = ape_other - ape_ref

    rng = np.random.default_rng(seed)
    n = len(y)
    d_mape = np.empty(n_boot)
    d_rmse = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d_mape[b] = ape_other[idx].mean() - ape_ref[idx].mean()
        rmse_o = np.sqrt(((p_other[idx] - y[idx]) ** 2).mean())
        rmse_r = np.sqrt(((p_ref[idx] - y[idx]) ** 2).mean())
        d_rmse[b] = rmse_o - rmse_r

    try:
        w_stat, w_p = stats.wilcoxon(ape_other, ape_ref)
    except ValueError:
        w_stat, w_p = 0.0, 1.0
    t_stat, t_p = stats.ttest_rel(ape_other, ape_ref)

    return {
        "delta_MAPE_pp": float(diff_ape.mean()),
        "delta_MAPE_ci_low": float(np.percentile(d_mape, 2.5)),
        "delta_MAPE_ci_high": float(np.percentile(d_mape, 97.5)),
        "delta_RMSE_PKR": float(np.sqrt(((p_other - y) ** 2).mean()) - np.sqrt(((p_ref - y) ** 2).mean())),
        "delta_RMSE_ci_low": float(np.percentile(d_rmse, 2.5)),
        "delta_RMSE_ci_high": float(np.percentile(d_rmse, 97.5)),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
        "paired_t_p": float(t_p),
        "significant_0.05": bool(w_p < 0.05),
    }


def add_groups(df):
    g = df.copy()
    g["distance_band"] = pd.cut(g["distance_km"], [0, 100, 300, 600, 5000],
                                labels=["<=100 km", "100-300 km", "300-600 km", ">600 km"])
    g["weight_band"] = pd.cut(g["weight_kg"].fillna(g["weight_kg"].median()),
                              [0, 1000, 5000, 100000], labels=["<=1,000 kg", "1,000-5,000 kg", ">5,000 kg"])
    return g


def group_mape(df, pred, col):
    d = add_groups(df)
    d["ape"] = np.abs(pred - d["fare"]) / d["fare"] * 100
    out = d.groupby(col, observed=True)["ape"].agg(["mean", "count"]).rename(
        columns={"mean": "MAPE_%", "count": "n"})
    return out


def group_mape_with_ci(df, pred, col, n_boot=1000, seed=42):
    """Group-wise MAPE, Bias % and 95% bootstrap CIs (flags n < 50 subgroups)."""
    d = add_groups(df)
    d["ape"] = np.abs(pred - d["fare"]) / d["fare"] * 100
    d["signed"] = (pred - d["fare"]) / d["fare"] * 100
    rng = np.random.default_rng(seed)
    rows = []
    for grp, sub in d.groupby(col, observed=True):
        vals = sub["ape"].to_numpy()
        svals = sub["signed"].to_numpy()
        n = len(vals)
        if n >= 2:
            boots = [vals[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)]
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        else:
            lo, hi = float(vals.mean()), float(vals.mean())
        rows.append({
            "dimension": col,
            "group": str(grp),
            "n": int(n),
            "small_group": bool(n < 50),
            "MAPE_%": float(vals.mean()),
            "ci_low": lo,
            "ci_high": hi,
            "Bias_%": float(svals.mean()),
        })
    return pd.DataFrame(rows)

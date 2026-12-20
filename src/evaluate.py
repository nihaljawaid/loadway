"""Step 4 - metrics and group-wise evaluation."""
import numpy as np
import pandas as pd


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

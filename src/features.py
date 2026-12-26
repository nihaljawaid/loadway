"""Step 2 - feature engineering as scikit-learn transformers (fitted on train only)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

START = pd.Timestamp("2024-01-01")
CAT = ["vehicle_type", "cargo_type"]
VEHICLES = ["Suzuki Pickup", "Shehzore", "Mazda", "6-Wheeler Truck", "10-Wheeler Truck", "Trailer"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Imputes weight with the TRAIN median per vehicle type and builds features.

    Everything learned (medians) comes from the training fold only, which
    prevents leakage into validation/test data.
    """

    def __init__(self, use_cargo=False, use_time_of_day=False, use_cities=False,
                 use_trend=True, use_weight=True, use_interactions=False,
                 use_inv_dist=False, distance_only=False):
        self.use_cargo = use_cargo
        self.use_trend = use_trend
        self.use_weight = use_weight
        self.use_interactions = use_interactions
        self.use_time_of_day = use_time_of_day
        self.use_cities = use_cities
        self.use_inv_dist = use_inv_dist
        self.distance_only = distance_only

    def fit(self, X, y=None):
        self.median_by_vehicle_ = X.groupby("vehicle_type")["weight_kg"].median()
        self.global_median_ = X["weight_kg"].median()
        return self

    def transform(self, X):
        X = X.copy()
        w_missing = X["weight_kg"].isna()
        fill = X["vehicle_type"].map(self.median_by_vehicle_).fillna(self.global_median_)
        X["weight_kg"] = X["weight_kg"].fillna(fill)
        out = pd.DataFrame(index=X.index)
        out["distance_km"] = X["distance_km"].astype(float)
        out["log_distance"] = np.log1p(X["distance_km"].clip(lower=0))
        if self.distance_only:
            return out
        out["weight_kg"] = X["weight_kg"].astype(float)
        out["log_weight"] = np.log1p(X["weight_kg"].clip(lower=0))
        out["weight_missing"] = w_missing.astype(int)
        out["days_since_start"] = (X["date"] - START).dt.days
        if self.use_inv_dist:          # captures fixed minimum charge on short trips
            d_safe = X["distance_km"].clip(lower=1.0).astype(float)
            out["inv_distance"] = 1.0 / d_safe
            out["is_short_100km"] = (d_safe <= 100.0).astype(float)
        if self.use_interactions:      # distance and weight slopes per vehicle type
            for v in VEHICLES:
                m = (X["vehicle_type"] == v).astype(float)
                out[f"dist_x_{v}"] = X["distance_km"] * m
                out[f"wt_x_{v}"] = X["weight_kg"] * m
                if self.use_inv_dist:
                    out[f"inv_dist_x_{v}"] = (1.0 / X["distance_km"].clip(lower=1.0).astype(float)) * m
        out["vehicle_type"] = X["vehicle_type"]
        if self.use_cargo:
            out["cargo_type"] = X["cargo_type"]
        if self.use_time_of_day:
            out["hour"] = X["date"].dt.hour
            out["weekday"] = X["date"].dt.weekday
            out["month"] = X["date"].dt.month
        if self.use_cities:
            out["origin"] = X["origin"]
            out["destination"] = X["destination"]
        return out


def make_preprocessor(kind, **fb_kwargs):
    """kind='linear' -> scaled numerics + one-hot; kind='tree' -> ordinal-free one-hot."""
    fb = FeatureBuilder(**fb_kwargs)
    if fb.distance_only:
        num_tf = StandardScaler() if kind == "linear" else "passthrough"
        ct = ColumnTransformer([("num", num_tf, ["distance_km", "log_distance"])])
        return fb, ct
    cat_cols = [c for c in ["vehicle_type", "cargo_type", "origin", "destination"]
                if (c in ["vehicle_type"]) or
                (c == "cargo_type" and fb.use_cargo) or
                (c in ("origin", "destination") and fb.use_cities)]
    num_cols = ["distance_km", "log_distance"]
    if fb.use_weight:
        num_cols += ["weight_kg", "log_weight", "weight_missing"]
    if fb.use_trend:
        num_cols += ["days_since_start"]
    if fb.use_inv_dist:
        num_cols += ["inv_distance", "is_short_100km"]
    if fb.use_interactions:
        num_cols += [f"{k}_x_{v}" for v in VEHICLES for k in ("dist", "wt")]
        if fb.use_inv_dist:
            num_cols += [f"inv_dist_x_{v}" for v in VEHICLES]
    if fb.use_time_of_day:
        num_cols += ["hour", "weekday", "month"]
    num_tf = StandardScaler() if kind == "linear" else "passthrough"
    ct = ColumnTransformer([
        ("num", num_tf, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    return fb, ct

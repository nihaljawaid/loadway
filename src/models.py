"""Step 3 - baselines and candidate models."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from . import config as C
from .features import make_preprocessor


class FlatPerKm(BaseEstimator, RegressorMixin):
    """Baseline B1 - today's practice: one flat PKR/km rate for every job."""

    def fit(self, X, y):
        self.rate_ = y.sum() / X["distance_km"].sum()
        return self

    def predict(self, X):
        return X["distance_km"].to_numpy() * self.rate_


class VehiclePerKm(BaseEstimator, RegressorMixin):
    """Baseline B2 - a smarter rule: one PKR/km rate per vehicle type."""

    def fit(self, X, y):
        g = y.groupby(X["vehicle_type"]).sum() / X["distance_km"].groupby(X["vehicle_type"]).sum()
        self.rates_ = g
        self.fallback_ = y.sum() / X["distance_km"].sum()
        return self

    def predict(self, X):
        r = X["vehicle_type"].map(self.rates_).fillna(self.fallback_).to_numpy()
        return X["distance_km"].to_numpy() * r


def _wrap(prep_kind, reg, **fb):
    fbuild, ct = make_preprocessor(prep_kind, **fb)
    pipe = Pipeline([("features", fbuild), ("prep", ct), ("reg", reg)])
    # Fit on log(fare): fares are right-skewed (Assignment 3, Figure 1) and
    # errors are judged in percent, so a log target matches MAPE.
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


def ridge_model(alpha=1.0, **fb):
    return _wrap("linear", Ridge(alpha=alpha), **fb)


def gbm_model(learning_rate=0.1, max_depth=None, max_iter=200, min_samples_leaf=20, **fb):
    reg = HistGradientBoostingRegressor(
        learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
        min_samples_leaf=min_samples_leaf, random_state=C.SEED)
    return _wrap("tree", reg, **fb)

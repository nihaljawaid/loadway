"""Step 3 - baselines and candidate models."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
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


class HybridRidgeGBM(BaseEstimator, RegressorMixin):
    """Two-stage residual model in log(fare) space.

    Stage 1: Ridge captures the smooth global trend (extrapolating price drift)
             and main multiplicative effects (distance, weight, vehicle).
    Stage 2: HistGradientBoosting learns any remaining non-linear residuals
             (short-trip minimum-charge curvature, higher-order interactions).
    """

    def __init__(self, alpha=0.1, learning_rate=0.05, max_depth=4,
                 max_iter=200, min_samples_leaf=30,
                 use_interactions=True, use_inv_dist=True):
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.use_interactions = use_interactions
        self.use_inv_dist = use_inv_dist

    def fit(self, X, y):
        log_y = np.log(np.asarray(y, float))
        fb_l, ct_l = make_preprocessor(
            "linear", use_interactions=self.use_interactions, use_inv_dist=self.use_inv_dist)
        self.ridge_pipe_ = Pipeline([("features", fb_l), ("prep", ct_l), ("reg", Ridge(alpha=self.alpha))])
        self.ridge_pipe_.fit(X, log_y)
        resid = log_y - self.ridge_pipe_.predict(X)
        fb_t, ct_t = make_preprocessor(
            "tree", use_interactions=False, use_trend=False, use_inv_dist=self.use_inv_dist)
        self.gbm_pipe_ = Pipeline([
            ("features", fb_t), ("prep", ct_t),
            ("reg", HistGradientBoostingRegressor(
                learning_rate=self.learning_rate, max_depth=self.max_depth,
                max_iter=self.max_iter, min_samples_leaf=self.min_samples_leaf,
                random_state=C.SEED))])
        self.gbm_pipe_.fit(X, resid)
        return self

    def predict(self, X):
        return np.exp(self.ridge_pipe_.predict(X) + self.gbm_pipe_.predict(X))


def _wrap(prep_kind, reg, **fb):
    fbuild, ct = make_preprocessor(prep_kind, **fb)
    pipe = Pipeline([("features", fbuild), ("prep", ct), ("reg", reg)])
    # Fit on log(fare): fares are right-skewed (Assignment 3, Figure 1) and
    # errors are judged in percent, so a log target matches MAPE.
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


def ridge_model(alpha=1.0, **fb):
    return _wrap("linear", Ridge(alpha=alpha), **fb)


def distance_only_model(alpha=0.1):
    """Distance-only Ridge (log target) to formally test Assignment 3 hypothesis H1."""
    return _wrap("linear", Ridge(alpha=alpha), distance_only=True)


def gbm_model(learning_rate=0.1, max_depth=None, max_iter=200, min_samples_leaf=20, **fb):
    reg = HistGradientBoostingRegressor(
        learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
        min_samples_leaf=min_samples_leaf, random_state=C.SEED)
    return _wrap("tree", reg, **fb)


def rf_model(n_estimators=200, max_depth=14, min_samples_leaf=4, **fb):
    reg = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=C.SEED, n_jobs=1)
    return _wrap("tree", reg, **fb)


def hybrid_model(alpha=0.1, learning_rate=0.05, max_depth=4, max_iter=200,
                 min_samples_leaf=30, use_interactions=True, use_inv_dist=True):
    return HybridRidgeGBM(
        alpha=alpha, learning_rate=learning_rate, max_depth=max_depth,
        max_iter=max_iter, min_samples_leaf=min_samples_leaf,
        use_interactions=use_interactions, use_inv_dist=use_inv_dist)

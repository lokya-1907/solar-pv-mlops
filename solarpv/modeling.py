"""Model zoo, pipeline construction and tuning spaces."""
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, TweedieRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import config as C
from .features import FeatureBuilder


class NonNegativeRegressor(BaseEstimator, RegressorMixin):
    """Wraps a regressor so predicted AC power is never negative (physical constraint)."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.maximum(self.estimator_.predict(X), 0.0)


def base_estimators(seed=C.RANDOM_STATE) -> dict:
    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "hist_gbm": HistGradientBoostingRegressor(random_state=seed),
        "mlp": MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=800, random_state=seed),
        "glm_log_link": TweedieRegressor(power=0, link="log", alpha=1e-3, max_iter=5000),
        "svr_rbf": SVR(C=100.0, epsilon=1.0),
    }


def build_pipeline(estimator, feature_set: str) -> Pipeline:
    """features (shared FeatureBuilder) -> scaler (fit on train only) -> non-negative regressor."""
    return Pipeline([
        ("features", FeatureBuilder(feature_set)),
        ("scaler", StandardScaler()),
        ("model", NonNegativeRegressor(estimator)),
    ])


def search_spaces(seed=C.RANDOM_STATE) -> dict:
    """name -> (kind, param_distributions, n_iter). Param names target the wrapped estimator."""
    p = "model__estimator__"
    return {
        "ridge": ("grid", {p + "alpha": list(np.logspace(-3, 3, 13))}, None),
        "glm_log_link": ("grid", {p + "alpha": list(np.logspace(-7, 2, 19))}, None),
        "hist_gbm": ("random", {
            p + "learning_rate": loguniform(0.02, 0.3),
            p + "max_leaf_nodes": randint(4, 40),
            p + "min_samples_leaf": randint(5, 40),
            p + "l2_regularization": loguniform(1e-4, 10),
            p + "max_iter": randint(100, 600),
        }, 15),
        "mlp": ("random", {
            p + "hidden_layer_sizes": [(32,), (64,), (32, 32)],
            p + "alpha": loguniform(1e-5, 1e-1),
            p + "learning_rate_init": loguniform(1e-4, 1e-2),
        }, 5),
        "svr_rbf": ("random", {
            p + "C": loguniform(1, 1000), p + "epsilon": loguniform(0.1, 5),
            p + "gamma": loguniform(1e-3, 1),
        }, 15),
    }

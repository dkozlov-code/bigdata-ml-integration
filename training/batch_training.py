import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.features import BASE, FEATURES, TARGET


def anchor(frame, seasonal: bool) -> np.ndarray:
    if seasonal:
        aligned = 0.55 * frame.lag_7d + 0.45 * frame.weekly_mean
        # A long-term level adjustment affects every forecast slot equally.
        return aligned.fillna(frame.lag_48h).fillna(frame.mean_7d).clip(lower=1).to_numpy()
    return frame.lag_48h.fillna(frame.lag_72h).fillna(frame.mean_7d).clip(lower=1).to_numpy()


class BatchModel:
    def __init__(self, estimator, seasonal: bool):
        self.estimator = estimator
        self.seasonal = seasonal
        self.columns = FEATURES if seasonal else BASE

    def fit(self, frame):
        if self.estimator is not None:
            residual = np.log1p(frame[TARGET]) - np.log1p(anchor(frame, self.seasonal))
            self.estimator.fit(frame[self.columns], residual)
        return self

    def predict(self, frame) -> np.ndarray:
        base = anchor(frame, self.seasonal)
        if self.estimator is None:
            return base
        residual = self.estimator.predict(frame[self.columns])
        return np.maximum(np.expm1(np.log1p(base) + residual), 0)


def make_model(name: str, seasonal: bool = True) -> BatchModel:
    estimators = {
        "seasonal_naive": None,
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=15)),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1,
            random_state=42,
            early_stopping=False,
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=60, max_depth=7, min_samples_leaf=6, random_state=42
            ),
        ),
    }
    return BatchModel(estimators[name], seasonal)


NAMES = ("ridge", "hist_gradient_boosting", "random_forest", "seasonal_naive")

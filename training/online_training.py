import numpy as np
from river import linear_model, optim, preprocessing

from training.batch_training import anchor
from training.features import AS_OF, FEATURES, SLOTS, TARGET
from training.store import online, push


class OnlineModel:
    def __init__(self):
        self.estimator = preprocessing.StandardScaler() | linear_model.LinearRegression(
            optimizer=optim.SGD(0.004), intercept_lr=0.01, clip_gradient=2
        )

    def learn(self, frame, observed):
        residuals = np.log1p(observed) - np.log1p(anchor(frame, True))
        # A partial data outage or holiday spike should not erase the weekly anchor in one update.
        bounded = np.clip(residuals, -0.25, 0.25)
        for features, residual in zip(frame[FEATURES].fillna(0).to_dict("records"), bounded):
            self.estimator.learn_one(features, float(residual))

    def predict(self, frame) -> np.ndarray:
        residuals = [
            self.estimator.predict_one(features)
            for features in frame[FEATURES].fillna(0).to_dict("records")
        ]
        correction = np.clip(residuals, -0.12, 0.12)
        return np.maximum(np.expm1(np.log1p(anchor(frame, True)) + correction), 0)


def capture(store, day):
    """Consume a forecast event, materialize its vintage and capture before labels arrive."""
    push(store, day)
    return online(store, day[SLOTS].tolist(), int(day[AS_OF].iloc[0])).reset_index(drop=True)


def accept_labels(model, captured, day):
    observed = day[TARGET].to_numpy()
    present = np.isfinite(observed)
    model.learn(captured[present], observed[present])
    return int(present.sum())

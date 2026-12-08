from time import perf_counter, process_time

import numpy as np

from training.features import FEATURES, TARGET

MAPE_LIMIT = 0.15
P95_LIMIT_MS = 50


def quality(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    mask = np.isfinite(actual) & (actual > 0)
    if not mask.any() or not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("Invalid prediction or no positive observations to score")
    error = np.abs(predicted[mask] - actual[mask])
    return {
        "mape": float(np.mean(error / actual[mask])),
        "mae": float(np.mean(error)),
        "wape": float(np.sum(error) / np.sum(actual[mask])),
        "n": int(mask.sum()),
    }


def latency(model, frame, count=60) -> dict:
    chunks = [frame.iloc[[i]][FEATURES] for i in range(min(len(frame), count))]
    model.predict(chunks[0])
    samples = []
    for i in range(count):
        start = perf_counter()
        model.predict(chunks[i % len(chunks)])
        samples.append((perf_counter() - start) * 1000)
    return {f"p{p}_ms": float(np.percentile(samples, p)) for p in (50, 95, 99)}


def fit_timed(model, frame) -> tuple[float, float]:
    wall, cpu = perf_counter(), process_time()
    model.fit(frame)
    return perf_counter() - wall, process_time() - cpu


def validate(model, holdout) -> dict:
    results = quality(holdout[TARGET], model.predict(holdout[FEATURES]))
    results.update(latency(model, holdout))
    results["passed"] = results["mape"] < MAPE_LIMIT and results["p95_ms"] < P95_LIMIT_MS
    return results

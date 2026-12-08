import json
import logging
import os
from pathlib import Path

import httpx
import numpy as np
from river.drift import ADWIN
from scipy.stats import ks_2samp

from training.evaluation import quality
from training.features import FEATURES, TARGET

DATA_ALERT = 0.20
DATA_RETRAIN = 0.30
QUALITY_ALERT = 0.05
QUALITY_RETRAIN = 0.10
CONTINUOUS = ["lag_48h", "lag_72h", "lag_7d", "weekly_mean", "mean_24h", "mean_7d"]
LOG = logging.getLogger(__name__)


def psi(reference, current, bins=10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if not ref.size or not cur.size:
        return 0.0  # Missing values are monitored independently.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    if np.ptp(ref) == 0:
        edges = np.array([ref[0], np.nextafter(ref[0], np.inf)])
    edges = np.r_[-np.inf, edges, np.inf]
    ref_hist = np.histogram(ref, edges)[0].astype(float) + 0.5
    cur_hist = np.histogram(cur, edges)[0].astype(float) + 0.5
    ref_hist /= ref_hist.sum()
    cur_hist /= cur_hist.sum()
    return float(np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist)))


def describe_shift(reference, current) -> dict:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref_valid, cur_valid = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    ks = ks_2samp(ref_valid, cur_valid) if ref_valid.size and cur_valid.size else None
    return {
        "psi": psi(ref, cur),
        "ks": float(ks.statistic) if ks else None,
        "ks_p": float(ks.pvalue) if ks else None,
        "missing_reference": float((~np.isfinite(ref)).mean()),
        "missing_current": float((~np.isfinite(cur)).mean()),
        "reference_range": [float(ref_valid.min()), float(ref_valid.max())]
        if ref_valid.size
        else [],
        "current_range": [float(cur_valid.min()), float(cur_valid.max())] if cur_valid.size else [],
        "out_of_range": int(((cur_valid < ref_valid.min()) | (cur_valid > ref_valid.max())).sum())
        if ref_valid.size
        else None,
    }


def monitor(model, reference, current) -> dict:
    features = {name: describe_shift(reference[name], current[name]) for name in FEATURES}
    score = max(features[name]["psi"] for name in CONTINUOUS)
    ref_prediction = model.predict(reference[FEATURES])
    cur_prediction = model.predict(current[FEATURES])
    baseline = quality(reference[TARGET], ref_prediction)
    measured = quality(current[TARGET], cur_prediction)
    deterioration = measured["mape"] - baseline["mape"]
    detector = ADWIN(delta=0.01)
    alarms = []
    for frame, prediction in ((reference, ref_prediction), (current, cur_prediction)):
        for timestamp, actual, estimate in zip(frame.target_time, frame[TARGET], prediction):
            if actual > 0:
                detector.update(min(abs(float(estimate) - actual) / actual, 1))
                if detector.drift_detected and frame is current:
                    alarms.append(timestamp.isoformat())
    return {
        "score": score,
        "features": features,
        "predictions": describe_shift(ref_prediction, cur_prediction),
        "baseline_mape": baseline["mape"],
        "current_mape": measured["mape"],
        "mape_increase": deterioration,
        "concept_alerts": alarms,
        "data_alert": score > DATA_ALERT,
        "quality_alert": deterioration > QUALITY_ALERT,
        "missing_alert": any(
            item["missing_current"] - item["missing_reference"] > 0.05 for item in features.values()
        ),
    }


def retrain_reasons(report, day, last_retrain) -> list[str]:
    reasons = []
    if report["score"] > DATA_RETRAIN:
        reasons.append("data drift")
    if report["mape_increase"] > QUALITY_RETRAIN or report["concept_alerts"]:
        reasons.append("quality degradation")
    if last_retrain is None or (day - last_retrain).days >= 7:
        reasons.append("weekly refresh")
    return reasons


def alert(path: Path, payload: dict):
    line = json.dumps(payload, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(line + "\n")
    webhook = os.getenv("SLACK_WEBHOOK_URL")
    if webhook:
        try:
            httpx.post(
                webhook, json={"text": f"ML monitoring: {line}"}, timeout=5
            ).raise_for_status()
        except httpx.HTTPError:
            LOG.warning("Slack delivery failed; alert retained in %s", path)

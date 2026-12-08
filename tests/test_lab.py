import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api.release import Canary, is_canary
from monitoring.drift_detection import psi, retrain_reasons
from sensor.experiment import alarms
from training import store
from training.features import AS_OF, FEATURES, SLOTS, calculate_day, read_hourly


def test_point_in_time_and_online_staleness(tmp_path):
    hourly = read_hourly(Path("data/sample/hourly.csv.gz"))
    old = calculate_day(hourly, "2016-01-20")
    new = calculate_day(hourly, "2016-01-21")
    examples = pd.concat([old, new], ignore_index=True)
    feast = store.setup(tmp_path, examples)
    offline = store.historical(feast, examples)
    store.push(feast, old)
    assert store.verify(feast, old, offline.iloc[:24]) == 24 * len(FEATURES)
    store.push(feast, new)
    assert store.verify(feast, new, offline.iloc[24:]) == 24 * len(FEATURES)
    with pytest.raises(LookupError):
        store.online(feast, old[SLOTS].tolist(), int(old[AS_OF].iloc[0]))


def test_psi_and_retrain_thresholds():
    baseline = np.linspace(10, 30, 200)
    assert psi(baseline, baseline) == 0
    drift = psi(baseline, baseline * 1.75)
    assert drift > 0.30
    report = {"score": drift, "mape_increase": 0.12, "concept_alerts": []}
    assert retrain_reasons(report, date(2026, 12, 8), date(2026, 12, 1)) == [
        "data drift",
        "quality degradation",
        "weekly refresh",
    ]


def test_rollback_disables_canary_and_survives_reload(tmp_path):
    class Broken:
        def predict(self, features):
            raise RuntimeError("Deliberately failed candidate")

    canary = Canary(tmp_path, "2", Broken())
    assert canary.evaluate(pd.DataFrame({"x": [1]}), np.array([4.0]), shadow=False) is None
    assert canary.status()["disabled"]
    assert json.loads((tmp_path / "rollback-2.json").read_text())["reason"] == "prediction error"
    assert Canary(tmp_path, "2", Broken()).disabled
    assert not Canary(tmp_path, "3", Broken()).disabled
    rate = np.mean([is_canary(f"test-{i}") for i in range(10_000)])
    assert 0.04 < rate < 0.06


def test_alarm_requires_both_signals_persistence_and_cooldown():
    times = pd.date_range("2020-01-01", periods=9, freq="h")
    probability = [0.9, 0.9, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    cusum = [1, 4, 4, 4, 4, 4, 4, 4, 4]
    assert alarms(probability, cusum, [True] * 9, times, 0.5, 3, 2, 4) == [times[4], times[8]]

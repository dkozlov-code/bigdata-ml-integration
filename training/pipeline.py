import argparse
import copy
import fcntl
import json
import logging
import os
import tempfile
from collections import deque
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time, sleep

import numpy as np
import pandas as pd

import mlflow
from monitoring.drift_detection import alert, monitor, retrain_reasons
from scripts.prepare import NY
from sensor.experiment import run as sensor_run
from training import registry, store
from training.batch_training import NAMES, make_model
from training.evaluation import fit_timed, quality, validate
from training.features import AS_OF, SLOTS, TARGET, calculate_day, read_hourly, snapshots
from training.online_training import OnlineModel, accept_labels, capture
from training.reporting import eda, plot_replay, write_json

RUNTIME = Path(os.getenv("LAB_RUNTIME", "runtime")).resolve()
INPUT = Path(os.getenv("TAXI_HOURLY", "data/sample/hourly.csv.gz"))
SOURCE = os.getenv("TAXI_DATASET", "demo")
REPORTS = RUNTIME / "reports"
MANIFEST = RUNTIME / "serve.json"
SENSOR = Path("data/sample/ambient_temperature_system_failure.csv")
LOG = logging.getLogger(__name__)


def full_days(frame):
    sizes = frame.groupby("issue_date")[TARGET].count()
    return sizes.index[sizes >= 23]


def split(frame):
    complete = full_days(frame)
    if len(complete) < 38:
        raise ValueError("Provide at least 38 complete eligible service days")
    val_start, replay_start, test_start = complete[-30], complete[-22], complete[-7]
    return val_start, replay_start, test_start


def known(frame, cutoff):
    return frame.loc[(frame.issue_date <= cutoff - pd.Timedelta(days=2)) & frame[TARGET].notna()]


def period(frame, start, end=None):
    days = full_days(frame)
    select = days[days >= start]
    if end is not None:
        select = select[select < end]
    return frame.loc[frame.issue_date.isin(select) & frame[TARGET].notna()]


def select_model(frame, val_start, replay_start):
    train = known(frame, val_start)
    valid = period(frame, val_start, replay_start - pd.Timedelta(days=1))
    # Prototype sample retains complete recent days and any earlier seasonal context.
    sample = train.tail(2000)
    comparison = {}
    for name in NAMES:
        model = make_model(name)
        wall, cpu = fit_timed(model, sample)
        metrics = validate(model, valid) | {"fit_wall_s": wall, "fit_cpu_s": cpu}
        registry.record(
            "taxi-prototypes",
            name,
            model,
            valid,
            {"family": name, "dataset": SOURCE, "rows": len(sample)},
            metrics,
        )
        comparison[name] = metrics
    learned = [name for name in NAMES if name != "seasonal_naive"]
    winner = min(learned, key=lambda name: comparison[name]["mape"])
    return winner, comparison, train


def replay(feast, offline, start, test_start, winner):
    online = OnlineModel()
    queue = deque()
    rows = []
    initial_batch = initial_online = None
    updates, update_cpu = 0, 0.0
    horizons = {h: {"batch": [], "online": []} for h in range(1, 25)}
    for date, day in offline.groupby("issue_date", sort=True):
        while queue and queue[0][0] <= date - pd.Timedelta(days=2):
            _, features, finalized = queue.popleft()
            tick = process_time()
            updates += accept_labels(online, features, finalized)
            update_cpu += process_time() - tick
        tick = perf_counter()
        features = capture(feast, day)
        materialize_s = perf_counter() - tick
        if date >= start and day[TARGET].count() >= 23:
            batch = make_model(winner)
            training = known(offline, date)
            wall, cpu = fit_timed(batch, training)
            predictions = {"batch": batch.predict(features), "online": online.predict(features)}
            b = quality(day[TARGET], predictions["batch"])
            o = quality(day[TARGET], predictions["online"])
            for h, actual in enumerate(day[TARGET], 1):
                if pd.notna(actual) and actual > 0:
                    for strategy, forecast in predictions.items():
                        horizons[h][strategy].append(abs(forecast[h - 1] - actual) / actual)
            rows.append(
                {
                    "day": date.date().isoformat(),
                    "batch_mape": b["mape"],
                    "online_mape": o["mape"],
                    "batch_mae": b["mae"],
                    "online_mae": o["mae"],
                    "batch_fit_wall_s": wall,
                    "batch_fit_cpu_s": cpu,
                    "batch_rows": len(training),
                    "online_update_cpu_s_total": update_cpu,
                    "online_events_total": updates,
                    "snapshot_write_read_s": materialize_s,
                }
            )
            if date == test_start:
                initial_batch, initial_online = batch, copy.deepcopy(online)
        queue.append((date, features, day))
    if initial_batch is None:
        raise ValueError("Test day did not occur in the stream")
    by_horizon = {
        h: {strategy: float(np.mean(errors)) for strategy, errors in scores.items()}
        for h, scores in horizons.items()
        if scores["batch"]
    }
    return initial_batch, initial_online, rows, by_horizon


def publish(batch, online, holdout, selected, report, *, refresh):
    metadata = {"dataset": SOURCE, "family": selected}
    batch_metrics = validate(batch, holdout)
    online_metrics = validate(online, holdout)
    batch_id = registry.record(
        "taxi-batch",
        "daily-batch",
        batch,
        holdout,
        metadata,
        batch_metrics,
        register=True,
    )
    online_id = registry.record(
        "taxi-online",
        "river-stream",
        online,
        holdout,
        metadata | {"family": "river_linear"},
        online_metrics,
        register=True,
    )
    good = sorted(
        (metrics["mape"], version, strategy)
        for metrics, version, strategy in (
            (batch_metrics, batch_id, "batch"),
            (online_metrics, online_id, "online"),
        )
        if metrics["passed"]
    )
    champion = registry.lookup("champion")
    candidate = registry.lookup("candidate")
    if champion is None:
        if not good:
            raise RuntimeError(
                f"No model passed deployment gates: {batch_metrics=} {online_metrics=}"
            )
        _, champion, chosen = good.pop(0)
        registry.set_alias("champion", champion)
    else:
        chosen = "previous champion"
    if good:
        # A healthy previous champion continues serving while a validated challenger runs.
        candidate = good[0][1]
        registry.set_alias("candidate", candidate)
    report["versions"] = {
        "batch": batch_id,
        "online": online_id,
        "champion": champion,
        "candidate": candidate,
        "champion_strategy": chosen,
        "daily_refresh": refresh,
    }
    return batch_metrics, online_metrics


def drift_controls(model, reference):
    # Both samples contain half the slots of every reference day; flip the parity each day.
    parity = (reference[SLOTS] + reference.issue_date.dt.dayofyear) % 2
    left, right = reference.loc[parity == 0], reference.loc[parity == 1]
    control = monitor(model, left, right)
    shifted = right.copy()
    shifted[["lag_48h", "lag_72h", "lag_7d", "weekly_mean", "mean_24h", "mean_7d"]] *= 1.75
    shifted[TARGET] *= 0.55
    injected = monitor(model, left, shifted)
    if control["score"] >= 0.30 or injected["score"] <= 0.30:
        raise AssertionError(f"Unexpected control PSI: {control['score']=} {injected['score']=}")
    return control, injected


def run(*, refresh=False):
    started = perf_counter()
    input_modified = INPUT.stat().st_mtime_ns
    hourly = read_hourly(INPUT)
    direct = snapshots(hourly)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as temp:
        replay_store = store.setup(Path(temp), direct)
        offline = store.historical(replay_store, direct)
        val_start, replay_start, test_start = split(offline)
        winner, comparison, train = select_model(offline, val_start, replay_start)
        batch, online, rows, horizons = replay(
            replay_store, offline, replay_start, test_start, winner
        )
        holdout = period(offline, test_start)
        reference = period(
            offline, test_start - pd.Timedelta(days=29), test_start - pd.Timedelta(days=1)
        )
        latest = direct.issue_date.max()
        current = direct.loc[direct.issue_date == latest]
        reread = calculate_day(hourly, latest)
        matched = store.verify(replay_store, reread, offline.loc[offline.issue_date == latest])
    baseline = make_model(winner, seasonal=False)
    base_wall, base_cpu = fit_timed(baseline, known(offline, test_start))
    ablation = validate(baseline, holdout) | {"fit_wall_s": base_wall, "fit_cpu_s": base_cpu}
    clean = monitor(batch, reference, holdout)
    control, shifted = drift_controls(batch, reference)
    report = {
        "dataset": SOURCE,
        "input_modified_ns": input_modified,
        "validation_start": val_start.date().isoformat(),
        "replay_start": replay_start.date().isoformat(),
        "test_start": test_start.date().isoformat(),
        "issue_date": latest.date().isoformat(),
        "selection": winner,
        "prototypes": comparison,
        "feature_values_compared": matched,
        "ablation": ablation,
        "drift_score": control["score"],
        "observed_drift_score": clean["score"],
        "injected_drift_score": shifted["score"],
        "replay": rows,
        "horizon_mape": horizons,
    }
    report["batch"], report["online"] = publish(
        batch, online, holdout, winner, report, refresh=refresh
    )
    report["seasonal_naive_holdout"] = validate(make_model("seasonal_naive"), holdout)
    report["online_batch_difference"] = rows[-1]["online_mape"] - rows[-1]["batch_mape"]
    report["seasonality_impact"] = ablation["mape"] - report["batch"]["mape"]
    report["eda"] = eda(hourly, train, REPORTS)
    plot_replay(rows, REPORTS)
    write_json(REPORTS / "drift.json", clean)
    write_json(REPORTS / "drift_control.json", control)
    write_json(REPORTS / "drift_injected.json", shifted)
    mlflow.set_experiment("taxi-monitoring")
    with mlflow.start_run(run_name="baseline-and-shift"):
        mlflow.log_params({"dataset": SOURCE, "test_start": report["test_start"]})
        mlflow.log_metrics(
            {
                "observed_psi": clean["score"],
                "control_psi": control["score"],
                "injected_psi": shifted["score"],
                "mape_increase": clean["mape_increase"],
            }
        )
        mlflow.log_artifacts(str(REPORTS), artifact_path="reports")
    mlflow.set_experiment("taxi-strategy-comparison")
    with mlflow.start_run(run_name="24-hour-replay"):
        for i, row in enumerate(rows):
            mlflow.log_metrics({k: v for k, v in row.items() if k != "day"}, step=i)
        mlflow.log_metrics(
            {
                "frozen_batch_mape": report["batch"]["mape"],
                "frozen_online_mape": report["online"]["mape"],
                "online_batch_difference": report["online_batch_difference"],
                "seasonality_impact": report["seasonality_impact"],
            }
        )
        mlflow.log_dict(report, "comparison.json")
    if clean["data_alert"] or clean["quality_alert"] or clean["missing_alert"]:
        alert(
            RUNTIME / "alerts.jsonl",
            {"kind": "monitor", "psi": clean["score"], "mape_increase": clean["mape_increase"]},
        )
    serving = store.setup(RUNTIME / "feast", direct)
    store.push(serving, current)
    store.verify(serving, current, offline.loc[offline.issue_date == latest])
    champion = report["versions"]["champion"]
    forecast_model = registry.load(champion)
    features = store.online(serving, current[SLOTS].tolist(), int(current[AS_OF].iloc[0]))
    estimates = forecast_model.predict(features)
    issued_at = datetime.now(NY)
    valid_hours = current.target_time.dt.tz_localize(NY, nonexistent="NaT", ambiguous=True).notna()
    write_json(
        REPORTS / "forecast.json",
        {
            "issue_date": report["issue_date"],
            "issued_at": issued_at.isoformat(),
            "champion": champion,
            "forecast": [
                {"local_hour": when.isoformat(), "trips": float(estimate)}
                for when, estimate, valid in zip(current.target_time, estimates, valid_hours)
                if valid
            ],
        },
    )
    report["pipeline_elapsed_s"] = perf_counter() - started
    write_json(REPORTS / "summary.json", report)
    write_json(
        MANIFEST,
        {
            "issue_date": report["issue_date"],
            "cutoff": int(current[AS_OF].iloc[0]),
            "dataset": SOURCE,
        },
    )
    LOG.info(
        "Published %s issue %s with champion v%s (%.2f s)",
        SOURCE,
        report["issue_date"],
        champion,
        report["pipeline_elapsed_s"],
    )
    return report


def scheduled():
    evaluated = sla_alerted = None
    while True:
        now = datetime.now(NY)
        day = now.date()
        if now.hour >= 4:
            try:
                with (RUNTIME / "pipeline.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    report = json.loads((REPORTS / "summary.json").read_text())
                    last_refresh = datetime.fromtimestamp(
                        (REPORTS / "summary.json").stat().st_mtime, NY
                    )
                    drift = json.loads((REPORTS / "drift.json").read_text())
                    reasons = (
                        retrain_reasons(drift, day, last_refresh.date())
                        if evaluated != day and last_refresh.date() != day
                        else []
                    )
                    last_input = report["input_modified_ns"]
                    newer_input = INPUT.stat().st_mtime_ns != last_input
                    if newer_input or reasons:
                        LOG.info("04:00 refresh: %s", reasons or ["new daily partition"])
                        report = run(refresh=True)
                    evaluated = day
                    checked_at = datetime.now(NY)
                    forecast = json.loads((REPORTS / "forecast.json").read_text())
                    late = datetime.fromisoformat(forecast["issued_at"]).hour >= 6
                    live = os.getenv("LAB_LIVE") == "1"
                    current = forecast["issue_date"] == day.isoformat()
                    if (
                        live
                        and checked_at.hour >= 6
                        and (late or not current)
                        and sla_alerted != day
                    ):
                        alert(
                            RUNTIME / "alerts.jsonl",
                            {
                                "kind": "forecast SLA",
                                "issue": report["issue_date"],
                                "checked_at": checked_at.isoformat(),
                            },
                        )
                        sla_alerted = day
            except Exception:
                LOG.exception("Scheduled refresh failed; retrying on the next tick")
        sleep(60)


def main():
    parser = argparse.ArgumentParser(
        description="Run the TLC experiment and publish the forecast stack"
    )
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--skip-sensor", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.skip_sensor and (not args.schedule or not (REPORTS / "sensor.json").is_file()):
            sensor_run(SENSOR, REPORTS)
        summary = REPORTS / "summary.json"
        ready = MANIFEST.is_file() and summary.is_file()
        if (
            not args.schedule
            or not ready
            or (json.loads(summary.read_text())["input_modified_ns"] != INPUT.stat().st_mtime_ns)
        ):
            run(refresh=ready)
    if args.schedule:
        scheduled()


if __name__ == "__main__":
    main()

"""NAB temperature backtest with simulated actions."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from training.reporting import write_json

H = 12
QUANTILES = (0.90, 0.95)
LAGS = [0, 1, 2, 3, 5, 11, 23, 47, 167]
FIRST = pd.Timestamp("2013-12-15"), pd.Timestamp("2013-12-30 23:00")
SECOND = pd.Timestamp("2014-03-29"), pd.Timestamp("2014-04-20 23:00")
FIT_END = pd.Timestamp("2013-11-25")
RESIDUAL_END = pd.Timestamp("2013-12-10")
TEST_START = pd.Timestamp("2014-01-01")
TOLERANCE = pd.Timedelta(hours=72)
FALSE_COST = 200
MISS_COST = 5_000
LATE_HOUR_COST = 40


def lag_matrix(values):
    return pd.concat([values.shift(lag).rename(f"lag_{lag}") for lag in LAGS], axis=1)


def fit_predict(values, observed):
    matrix = lag_matrix(values)
    train_origins = matrix.index < FIT_END - pd.Timedelta(hours=H)
    point_direct = []
    quantile_direct = {q: [] for q in QUANTILES}
    recursion = values.to_numpy()[
        np.maximum(np.arange(len(values))[:, None] - np.arange(max(LAGS) + 1), 0)
    ]
    recursive = []
    for step in range(1, H + 1):
        y = observed.shift(-step)
        mask = train_origins & matrix.notna().all(axis=1) & y.notna()
        common = {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_child_samples": 25,
            "verbosity": -1,
            "n_jobs": 1,
            "random_state": 42,
        }
        point = LGBMRegressor(**common).fit(matrix[mask], y[mask])
        point_direct.append(point.predict(matrix))
        for q in QUANTILES:
            upper = LGBMRegressor(objective="quantile", alpha=q, **common).fit(
                matrix[mask], y[mask]
            )
            quantile_direct[q].append(upper.predict(matrix))
        if step == 1:
            one_step = point
        x = pd.DataFrame(recursion[:, LAGS], columns=matrix.columns)
        prediction = one_step.predict(x)
        recursive.append(prediction)
        recursion = np.column_stack((prediction, recursion[:, :-1]))
    return {
        "direct": (
            np.array(point_direct).T,
            {q: np.array(values).T for q, values in quantile_direct.items()},
        ),
        "recursive": (np.array(recursive).T, None),
    }


def alarms(probability, cusum, eligible, times, p_star, threshold, persistence, cooldown):
    log, run = [], 0
    until = -1
    for i, (prob, excess) in enumerate(zip(probability, cusum)):
        run = run + 1 if eligible[i] and prob > p_star and excess > threshold else 0
        if run >= persistence and i >= until:
            log.append(times[i])
            until = i + cooldown
            run = 0
    return log


def alert_metrics(log, outage, elapsed_days):
    low, high = outage[0] - TOLERANCE, outage[1] + TOLERANCE
    near = [ts for ts in log if low <= ts <= high]
    false = [ts for ts in log if not low <= ts <= high]
    lead = (outage[0] - near[0]).total_seconds() / 3600 if near else None
    false_per_day = len(false) / elapsed_days
    return {
        "lead_hours": lead,
        "precision": len(near) / len(log) if log else 0.0,
        "recall": float(bool(near)),
        "false_alarms": len(false),
        "false_per_day": false_per_day,
        "missed": int(not near),
        "alarm_log": [
            {
                "timestamp": ts.isoformat(),
                "within_tolerance": low <= ts <= high,
                "actions_simulated": ["notify", "shed_load", "controlled_shutdown"],
            }
            for ts in log
        ],
        "cost": FALSE_COST * len(false)
        + MISS_COST * int(not near)
        + LATE_HOUR_COST * max(0, -lead if lead is not None else 0),
    }


def error_metrics(actual, point, quantiles, scale):
    absolute = np.abs(actual - point)
    pinball = {}
    for q, upper in quantiles.items():
        gap = actual - upper
        pinball[f"{q:.2f}"] = np.nanmean(np.maximum(q * gap, (q - 1) * gap), axis=0).tolist()
    return {
        "mae_by_h": np.nanmean(absolute, axis=0).tolist(),
        "mase_by_h": (np.nanmean(absolute, axis=0) / scale).tolist(),
        "pinball_by_quantile": pinball,
        "n_by_h": np.isfinite(actual).sum(axis=0).tolist(),
    }


def run(source: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    observed = raw.value.resample("h").mean()
    # Keep long gaps missing; never backfill from future measurements.
    values = observed.ffill(limit=3)
    timestamps = observed.index
    truth = np.column_stack([observed.shift(-step) for step in range(1, H + 1)])
    predicted = fit_predict(values, observed)
    residual_mask = (
        (timestamps >= FIT_END)
        & (timestamps < RESIDUAL_END - pd.Timedelta(hours=H))
        & values.notna().to_numpy()
        & np.isfinite(truth).all(axis=1)
    )
    train = observed.loc[observed.index < FIT_END]
    scale = float(train.diff().abs().mean())
    eligible = observed.notna().to_numpy()
    calibration = (timestamps >= RESIDUAL_END) & (timestamps < TEST_START)
    test = timestamps >= TEST_START
    common_score = truth.copy()
    common_score[~eligible] = np.nan
    critical_candidates = np.round(train.quantile([0.975, 0.99, 0.995]).to_numpy(), 2)
    risk_prior = FALSE_COST / (FALSE_COST + MISS_COST)
    results = {}
    for strategy, (point, quantiles) in predicted.items():
        residuals = truth[residual_mask] - point[residual_mask]
        if quantiles is None:
            quantiles = {q: point + np.quantile(residuals, q, axis=0) for q in QUANTILES}
        quantiles[0.95] = np.maximum(quantiles[0.90], quantiles[0.95])
        baseline = residuals[:, 0]
        cusum = np.zeros(len(point))
        for i in range(1, len(point)):
            if eligible[i] and eligible[i - 1]:
                z = (observed.iloc[i] - point[i - 1, 0] - np.mean(baseline)) / np.std(baseline)
                cusum[i] = max(0, cusum[i - 1] + z - 0.5)

        # Sample complete residual trajectories, preserving dependence across horizons.
        maxima = (point[:, None, :] + residuals[None, ::6, :]).max(axis=2)
        best = None
        for critical, p, bound, k, cool in product(
            critical_candidates, [risk_prior, 0.10, 0.20], [3, 5, 8], [2, 4, 6], [48, 96, 168]
        ):
            probability = (maxima[calibration] > critical).mean(axis=1)
            log = alarms(
                probability,
                cusum[calibration],
                eligible[calibration],
                timestamps[calibration],
                p,
                bound,
                k,
                cool,
            )
            metrics = alert_metrics(log, FIRST, float(calibration.sum()) / 24)
            key = metrics["cost"], -metrics["recall"], k, -cool
            if best is None or key < best[0]:
                best = (key, critical, p, bound, k, cool, metrics)
        _, critical, p, bound, k, cool, tuned = best
        probability = (maxima[test] > critical).mean(axis=1)
        log = alarms(probability, cusum[test], eligible[test], timestamps[test], p, bound, k, cool)
        final = alert_metrics(log, SECOND, float(test.sum()) / 24)
        results[strategy] = {
            "thresholds": {
                "critical": critical,
                "p_star": p,
                "cusum": bound,
                "persistence": k,
                "cooldown_hours": cool,
            },
            "calibration": tuned,
            "test": final,
            "forecast": error_metrics(
                common_score[test],
                point[test],
                {q: upper[test] for q, upper in quantiles.items()},
                scale,
            ),
        }
        calibration_log = [pd.Timestamp(event["timestamp"]) for event in tuned["alarm_log"]]
        plot_temperature(
            observed, point, quantiles[0.90], critical, calibration_log + log, strategy, out
        )
    plot_horizon(results, out)
    report = {
        "rows": len(raw),
        "missing_hours": int(observed.isna().sum()),
        "mase_scale": scale,
        "strategies": results,
    }
    write_json(out / "sensor.json", report)
    return report


def plot_temperature(observed, point, upper, threshold, log, strategy, out):
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), layout="constrained")
    for axis, outage in zip(axes, (FIRST, SECOND)):
        dates = observed.index[
            (observed.index >= outage[0] - TOLERANCE) & (observed.index <= outage[1] + TOLERANCE)
        ]
        origins = observed.index.get_indexer(dates) - H
        axis.plot(dates, observed.reindex(dates), label="Observed")
        axis.plot(dates, point[origins, -1], label=f"Point, +{H}h")
        upper_values = np.maximum(upper[origins, -1], point[origins, -1])
        axis.fill_between(dates, point[origins, -1], upper_values, alpha=0.25, label="To q0.90")
        axis.axhline(threshold, color="grey", linestyle="--", label="Critical temperature")
        axis.axvspan(*outage, alpha=0.13, color="red", label="Labeled incident")
        for ts in log:
            if dates[0] <= ts <= dates[-1]:
                axis.axvline(ts, color="darkorange", linewidth=1)
        axis.set_ylabel("Temperature (°F)")
        axis.legend(loc="upper left", ncol=3, fontsize=8)
    fig.savefig(out / f"sensor_{strategy}.png", dpi=125)
    plt.close(fig)


def plot_horizon(results, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric in zip(axes, ("mae", "mase", "pinball")):
        for name, result in results.items():
            forecast = result["forecast"]
            if metric == "pinball":
                for q, errors in forecast["pinball_by_quantile"].items():
                    ax.plot(range(1, H + 1), errors, label=f"{name} · {q}")
            else:
                ax.plot(range(1, H + 1), forecast[f"{metric}_by_h"], label=name)
        ax.set(xlabel="Forecast horizon, hours", ylabel=metric.upper())
        ax.legend()
    fig.savefig(out / "sensor_horizons.png", dpi=125)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/sample/ambient_temperature_system_failure.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("runtime/reports"))
    args = parser.parse_args()
    run(args.source, args.out)


if __name__ == "__main__":
    main()

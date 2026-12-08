import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def eda(hourly, sample, out: Path) -> dict:
    clean = sample.dropna(subset=["trips"])
    corr = clean.select_dtypes("number").drop(columns=["slot_id", "cutoff_epoch"]).corr()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    timeline, histogram, seasonal, correlation = axes.flat
    daily = hourly.resample("D").sum(min_count=1)
    timeline.plot(daily)
    timeline.set(ylabel="Trips per day", title="Demand and gaps between source months")
    histogram.hist(hourly, bins=45)
    histogram.set(xlabel="Trips per hour", ylabel="Hours", title="Hourly demand")
    for weekday, values in hourly.groupby(hourly.index.dayofweek >= 5):
        seasonal.plot(
            values.groupby(values.index.hour).mean(), label="Weekend" if weekday else "Weekday"
        )
    seasonal.set(xlabel="Local hour", ylabel="Mean trips", title="Seasonality")
    seasonal.legend()
    im = correlation.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    correlation.set_xticks(range(len(corr)), corr.columns, rotation=90)
    correlation.set_yticks(range(len(corr)), corr.columns)
    correlation.set_title("Pearson correlation (training only)")
    fig.colorbar(im, ax=correlation, shrink=0.7)
    fig.savefig(out / "eda.png", dpi=125)
    plt.close(fig)
    return {
        "hours": int(hourly.size),
        "zero_hours": int((hourly == 0).sum()),
        "skew": float(hourly.skew()),
        "median": float(hourly.median()),
        "p99": float(hourly.quantile(0.99)),
        "min": float(hourly.min()),
        "max": float(hourly.max()),
        "missing_features": {k: int(v) for k, v in sample.isna().sum().items() if v},
        "correlation_with_target": corr["trips"].drop("trips").to_dict(),
    }


def plot_replay(rows, out: Path):
    frame = pd.DataFrame(rows)
    days = pd.to_datetime(frame.day)
    fig, (ax, cost) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    for column in ["batch_mape", "online_mape"]:
        ax.plot(days, frame[column] * 100, marker=".", label=column)
    ax.axhline(15, color="grey", linestyle="--", label="15% target")
    ax.set(ylabel="MAPE, %")
    ax.legend()
    # Show CPU accumulated within the measured replay days for both strategies.
    online = frame.online_update_cpu_s_total
    cost.plot(days, frame.batch_fit_cpu_s.cumsum(), label="Batch")
    cost.plot(days, online - online.iloc[0], label="Online (since first issue)")
    cost.set(ylabel="Cumulative training CPU, s", xlabel="Service day (New York)")
    cost.legend()
    fig.autofmt_xdate()
    fig.savefig(out / "strategies.png", dpi=125)
    plt.close(fig)

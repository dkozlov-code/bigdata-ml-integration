"""Vintage features for a service day: 06:00 to 06:00, known at local midnight."""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from scripts.prepare import NY

SLOTS = "slot_id"
VIEW = "taxi_demand"
AS_OF = "cutoff_epoch"
EVENT = "event_timestamp"
BASE = ["lag_48h", "lag_72h", "mean_24h", "mean_7d", "holiday"]
SEASONAL = ["lag_7d", "weekly_mean", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend"]
FEATURES = BASE + SEASONAL
REFERENCES = [f"{VIEW}:{name}" for name in [*FEATURES, AS_OF]]
TARGET = "trips"


def read_hourly(path: Path) -> pd.Series:
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    timestamps = pd.to_datetime(frame.timestamp)
    if timestamps.duplicated().any() or (timestamps != timestamps.dt.floor("h")).any():
        raise ValueError("Expected distinct timestamps on the local hourly grid")
    values = pd.to_numeric(frame.trips, errors="raise")
    if timestamps.isna().any() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Input must contain valid timestamps and nonnegative trip counts")
    return pd.Series(values.to_numpy(dtype=float), index=timestamps, name=TARGET).sort_index()


def forecast_hours(day) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(day) + pd.Timedelta(hours=6), periods=24, freq="h")


def epoch_at_cutoff(day) -> int:
    return int(pd.Timestamp(day).tz_localize(NY).timestamp())


def calculate_day(hourly: pd.Series, day) -> pd.DataFrame:
    day = pd.Timestamp(day)
    hours = forecast_hours(day)
    recent = hourly.reindex(pd.date_range(day - pd.Timedelta(days=7), periods=168, freq="h"))
    valid_hours = recent.index.tz_localize(NY, nonexistent="NaT", ambiguous=True).notna()
    if recent.iloc[valid_hours].isna().any():
        raise ValueError(f"Incomplete seven-day history for {day.date()}")

    def lag(days: int):
        return hourly.reindex(hours - pd.Timedelta(days=days)).to_numpy()

    lag_week = pd.DataFrame({days: lag(days) for days in (7, 14, 21, 28)})
    calendar = holidays.country_holidays("US", years=hours.year.unique().tolist())
    return pd.DataFrame(
        {
            SLOTS: np.arange(24, dtype=np.int64),
            EVENT: day.tz_localize(NY).tz_convert("UTC"),
            AS_OF: epoch_at_cutoff(day),
            "issue_date": day,
            "target_time": hours,
            TARGET: hourly.reindex(hours).to_numpy(),
            "lag_48h": lag(2),
            "lag_72h": lag(3),
            "mean_24h": recent.iloc[-24:].mean(),
            "mean_7d": recent.mean(),
            "holiday": [float(ts.date() in calendar) for ts in hours],
            "lag_7d": lag_week[7],
            "weekly_mean": lag_week.mean(axis=1),
            "hour_sin": np.sin(2 * np.pi * hours.hour / 24),
            "hour_cos": np.cos(2 * np.pi * hours.hour / 24),
            "dow_sin": np.sin(2 * np.pi * hours.dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * hours.dayofweek / 7),
            "weekend": (hours.dayofweek >= 5).astype(float),
        }
    )


def snapshots(hourly: pd.Series) -> pd.DataFrame:
    if hourly.empty:
        raise ValueError("No hourly observations")
    days = pd.date_range(
        hourly.index.min().normalize() + pd.Timedelta(days=7),
        hourly.index.max().normalize() + pd.Timedelta(days=1),
        freq="D",
    )
    # A missing month is a gap, never evidence of zero demand.
    frames = []
    for day in days:
        if day - pd.Timedelta(hours=1) in hourly.index:
            try:
                frames.append(calculate_day(hourly, day))
            except ValueError as exc:
                if not str(exc).startswith("Incomplete seven-day history"):
                    raise
    if not frames:
        raise ValueError("No eligible forecast snapshots")
    return pd.concat(frames, ignore_index=True)

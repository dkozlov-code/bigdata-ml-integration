"""Generate the deterministic, synthetic demo input (not a subsample of NYC trips)."""

import numpy as np
import pandas as pd

from scripts.prepare import NY


def main():
    rng = np.random.default_rng(42)
    ts = pd.date_range("2016-01-01", "2016-04-01", freq="h", inclusive="left", tz=NY)
    hr, dow = ts.hour.to_numpy(), ts.dayofweek.to_numpy()
    mean = (
        1000
        + 4700 * np.exp(-(((hr - 18) / 5) ** 2))
        + (dow < 5) * 2600 * np.exp(-(((hr - 8) / 2.5) ** 2))
        + (dow >= 5) * 1600 * np.exp(-(((hr - 1) / 3) ** 2))
        + 300 * np.sin(2 * np.pi * dow / 7)
    )
    daily = rng.normal(1, 0.035, ts.normalize().nunique())
    counts = rng.poisson(mean * daily[pd.factorize(ts.normalize())[0]])
    pd.DataFrame({"timestamp": ts.tz_localize(None), "trips": counts}).to_csv(
        "data/sample/hourly.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()

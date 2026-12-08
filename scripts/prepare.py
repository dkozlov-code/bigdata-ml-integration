"""Project pickup timestamps and aggregate complete months without loading all trips."""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

NY = ZoneInfo("America/New_York")


def monthly_counts(db, file: Path, month: pd.Period) -> tuple[pd.DataFrame, dict]:
    if file.suffix == ".parquet":
        relation = db.read_parquet(str(file))
    else:
        relation = db.read_csv(str(file), all_varchar=True)
    names = {name.lower(): name for name in relation.columns}
    pickup = next(
        (names[key] for key in ("tpep_pickup_datetime", "pickup_datetime") if key in names), None
    )
    if pickup is None:
        raise ValueError(f"{file.name}: pickup timestamp column missing")
    pickup = '"' + pickup.replace('"', '""') + '"'
    grouped = relation.query(
        "trips",
        f"""
        SELECT date_trunc('hour', try_cast({pickup} AS TIMESTAMP)) AS timestamp,
               count(*) AS trips
        FROM trips GROUP BY 1
    """,
    ).df()
    grouped["timestamp"] = pd.to_datetime(grouped.timestamp)
    grid = pd.date_range(month.start_time, (month + 1).start_time, freq="h", inclusive="left")
    valid_hours = grid[grid.tz_localize(NY, nonexistent="NaT", ambiguous=True).notna()]
    inside = grouped.timestamp.isin(valid_hours)
    if not inside.any():
        raise ValueError(f"{file.name}: no pickups within {month}")
    counts = grouped.loc[inside].set_index("timestamp").reindex(valid_hours, fill_value=0)
    counts.index.name = "timestamp"
    stats = {
        "month": str(month),
        "rows": int(grouped.trips.sum()),
        "invalid_timestamp": int(grouped.loc[grouped.timestamp.isna(), "trips"].sum()),
        "outside_month_or_nonexistent_hour": int(
            grouped.loc[~inside & grouped.timestamp.notna(), "trips"].sum()
        ),
        "accepted": int(counts.trips.sum()),
    }
    return counts.reset_index(), stats


def prepare(source: Path, output: Path, months: list[str]):
    frames, stats = [], []
    with duckdb.connect(config={"threads": 4}) as db, tempfile.TemporaryDirectory() as temp:
        for value in months:
            month = pd.Period(value, "M")
            stem = f"yellow_tripdata_{month}"
            candidates = [source / f"{stem}{suffix}" for suffix in (".parquet", ".csv", ".csv.gz")]
            file = next((path for path in candidates if path.is_file()), None)
            archive = source / "nyc-yellow-taxi-trip-data.zip"
            if file is None and archive.is_file():
                with zipfile.ZipFile(archive) as zipped:
                    members = [
                        name for name in zipped.namelist() if Path(name).name == stem + ".csv"
                    ]
                    if len(members) != 1:
                        raise ValueError(f"Expected one {stem}.csv in the archive")
                    file = Path(temp) / (stem + ".csv")
                    with zipped.open(members[0]) as src, file.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
            if file is None:
                raise FileNotFoundError(f"No input for {month} in {source}")
            counts, audit = monthly_counts(db, file, month)
            frames.append(counts)
            stats.append(audit)
            if file.parent == Path(temp):
                file.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    pd.concat(frames, ignore_index=True).to_parquet(tmp, index=False)
    tmp.replace(output)
    pd.DataFrame(stats).to_csv(output.with_suffix(".audit.csv"), index=False)


def main():
    from scripts.download import MONTHS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/hourly.parquet"))
    parser.add_argument("--months", nargs="+", default=MONTHS)
    args = parser.parse_args()
    prepare(args.source, args.out, sorted(set(args.months)))


if __name__ == "__main__":
    main()

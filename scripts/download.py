"""Fetch the original TLC monthly releases or the Kaggle mirror."""

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

MONTHS = ("2015-01", "2016-01", "2016-02", "2016-03")
TLC = "https://d37ci6vzurychx.cloudfront.net/trip-data"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/elemento/nyc-yellow-taxi-trip-data"
NAB = (
    "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/"
    "ambient_temperature_system_failure.csv"
)


def fetch(url: str, target: Path) -> Path:
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    try:
        with urlopen(url, timeout=90) as response, temp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
            expected = response.headers.get("Content-Length")
        if expected and temp.stat().st_size != int(expected):
            raise OSError(f"Incomplete download: {url}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["tlc", "kaggle", "nab"], default="tlc", nargs="?")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.source == "tlc":
        names = [f"yellow_tripdata_{month}.parquet" for month in MONTHS]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for path in pool.map(lambda name: fetch(f"{TLC}/{name}", args.out / name), names):
                print(path)
    elif args.source == "kaggle":
        print(fetch(KAGGLE, args.out / "nyc-yellow-taxi-trip-data.zip"))
    else:
        print(fetch(NAB, args.out / "ambient_temperature_system_failure.csv"))


if __name__ == "__main__":
    main()

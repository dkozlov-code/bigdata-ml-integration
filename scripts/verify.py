"""Verify the assembled stack and benchmark the API over HTTP."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import httpx
import numpy as np
from feast import FeatureStore

from scripts.prepare import NY
from training import store
from training.evaluation import P95_LIMIT_MS
from training.features import calculate_day, forecast_hours, read_hourly
from training.pipeline import INPUT, REPORTS, RUNTIME
from training.reporting import write_json


def verify_features(manifest):
    hourly = read_hourly(INPUT)
    day = calculate_day(hourly, manifest["issue_date"])
    feast = FeatureStore(repo_path=str(RUNTIME / "feast"))
    offline = store.historical(feast, day)
    return store.verify(feast, day, offline)


def exercise(client, manifest):
    def request(body, status):
        response = client.post("/predict", json=body)
        assert response.status_code == status, response.text
        return response.json()

    hours = forecast_hours(manifest["issue_date"])
    available = hours.tz_localize(NY, nonexistent="NaT", ambiguous=True).notna()
    full = request({}, 200)
    assert [row["slot"] for row in full["forecast"]] == list(np.flatnonzero(available))
    for slot in (0, 23):
        assert request({"slot": slot}, 200)["forecast"][0]["slot"] == slot
    request({"slot": -1}, 422)
    request({"slot": 24}, 422)
    request({"issue_date": "bad date"}, 422)
    request({"issue_date": "2000-01-01"}, 404)
    for slot in np.flatnonzero(~available):
        request({"slot": int(slot)}, 422)


def benchmark(client, count, concurrent):
    body = {"slot": 0}
    for _ in range(10):
        client.post("/predict", json=body).raise_for_status()

    def measured(i):
        start = perf_counter()
        try:
            response = client.post("/predict", json={"slot": i % 2, "request_id": f"load-{i}"})
            succeeded = response.is_success
        except httpx.HTTPError:
            succeeded = False
        return (perf_counter() - start) * 1000, succeeded

    with ThreadPoolExecutor(max_workers=concurrent) as pool:
        start = perf_counter()
        outcomes = list(pool.map(measured, range(count)))
        elapsed = perf_counter() - start
    successful = [duration for duration, ok in outcomes if ok]
    errors = count - len(successful)
    assert successful, "No successful HTTP request"
    return {f"p{p}_ms": float(np.percentile(successful, p)) for p in (50, 95, 99)} | {
        "concurrency": concurrent,
        "requests": count,
        "errors": errors,
        "requests_per_second": count / elapsed,
        "errors_per_second": errors / elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--requests", type=int, default=160)
    parser.add_argument("--concurrent", type=int, default=4)
    args = parser.parse_args()
    if args.requests < 1 or args.concurrent < 1:
        parser.error("request and concurrency counts must be positive")
    report = json.loads((REPORTS / "summary.json").read_text())
    with httpx.Client(base_url=args.url, timeout=5) as client:
        manifest = client.get("/health").raise_for_status().json()
        exercise(client, manifest)
        measured = benchmark(client, args.requests, args.concurrent)
        measured["service"] = client.get("/health").raise_for_status().json()
        measured["http_counts"] = client.get("/metrics").raise_for_status().json()
    report["feature_values_compared"] = verify_features(manifest)
    write_json(REPORTS / "api_load.json", measured)
    print(json.dumps(measured, indent=2))
    assert report["feature_values_compared"] > 0
    assert report["drift_score"] < 0.30, f"Stable PSI: {report['drift_score']}"
    assert report["injected_drift_score"] > 0.30
    assert measured["errors"] == 0, measured
    assert measured["p95_ms"] < P95_LIMIT_MS, measured
    print("## METRICS ##")
    print("FEATURE_MATCH_TEST_PASSED=True")
    print(f"DATA_DRIFT_SCORE={report['drift_score']:.4f}")
    print(f"INFERENCE_LATENCY_MS={measured['p95_ms']:.2f}")
    print(f"ONLINE_BATCH_DIFFERENCE={report['online_batch_difference']:.4f}")
    print(f"UNIQUE_REQUIREMENT_IMPACT={report['seasonality_impact']:.4f}")


if __name__ == "__main__":
    main()

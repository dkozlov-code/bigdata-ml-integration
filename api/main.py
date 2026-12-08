import asyncio
import json
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from datetime import date
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from feast import FeatureStore
from pydantic import BaseModel, Field

import mlflow
from api.release import Canary, is_canary, predict
from scripts.prepare import NY
from training import registry, store
from training.features import forecast_hours

ROOT = Path(os.getenv("LAB_RUNTIME", "runtime")).resolve()
LOG = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    issue_date: date | None = None
    slot: int | None = Field(default=None, ge=0, le=23)
    request_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)


class Service:
    def __init__(self):
        self.champion = None
        self.candidate = None
        self.state = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow")
        self.shadow_capacity = BoundedSemaphore(4)
        self.calls = {"requests": 0, "http_4xx": 0, "http_5xx": 0, "shadow_dropped": 0}
        self.started_at = monotonic()
        self.samples = deque(maxlen=1000)
        self.buckets = deque(maxlen=61)
        self.lock = Lock()
        self.feature_read_lock = Lock()

    def add(self, name):
        with self.lock:
            self.calls[name] += 1

    def observe(self, started, status):
        with self.lock:
            now = monotonic()
            second = int(now)
            if not self.buckets or self.buckets[-1][0] != second:
                self.buckets.append([second, 0, 0])
            self.buckets[-1][1] += 1
            self.buckets[-1][2] += int(status >= 400)
            self.samples.append((now, (now - started) * 1000))
            if status >= 400:
                self.calls["http_5xx" if status >= 500 else "http_4xx"] += 1

    def metrics(self):
        now = monotonic()
        window = min(60.0, now - self.started_at)
        with self.lock:
            counts = dict(self.calls)
            requests, errors = 0, 0
            for second, count, failures in self.buckets:
                if second > int(now) - 60:
                    requests += count
                    errors += failures
            latencies = [ms for end, ms in self.samples if end > now - 60]
        percentiles = (50, 95, 99)
        times = np.percentile(latencies, percentiles).tolist() if latencies else [None] * 3
        return counts | {
            "window_seconds": window,
            "requests_per_second": requests / window,
            "errors_per_second": errors / window,
            **{f"p{p}_ms": value for p, value in zip(percentiles, times)},
        }

    def refresh(self):
        manifest = json.loads((ROOT / "serve.json").read_text())
        store_instance = FeatureStore(repo_path=str(ROOT / "feast"))
        champion_id = registry.lookup("champion")
        if champion_id is None:
            raise RuntimeError("Champion alias is missing")
        champion = self.champion
        if champion is None or champion[0] != champion_id:
            champion = (champion_id, registry.load(champion_id).unwrap_python_model().model)
        candidate = self.candidate
        candidate_id = registry.lookup("candidate")
        if candidate_id is None or candidate_id == champion_id:
            candidate = None
        elif candidate is None or candidate.version != candidate_id:
            try:
                model = registry.load(candidate_id).unwrap_python_model().model
                candidate = Canary(ROOT, candidate_id, model)
            except Exception:
                LOG.exception("Candidate %s unavailable", candidate_id)
                candidate = None
        self.champion, self.candidate = champion, candidate
        hours = forecast_hours(manifest["issue_date"])
        valid = hours.tz_localize(NY, nonexistent="NaT", ambiguous=True).notna()
        slots = {i: hour.isoformat() for i, hour in enumerate(hours) if valid[i]}
        self.state = (manifest, store_instance, champion, candidate, slots)

    def shadow(self, candidate, features, baseline):
        if not self.shadow_capacity.acquire(blocking=False):
            self.add("shadow_dropped")
            return

        def evaluate():
            try:
                candidate.evaluate(features, baseline, shadow=True)
            finally:
                self.shadow_capacity.release()

        self.executor.submit(evaluate)


@asynccontextmanager
async def lifespan(app):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    service = Service()
    app.state.service = service

    async def keep_fresh():
        while True:
            try:
                await asyncio.to_thread(service.refresh)
            except Exception:
                LOG.exception("Refresh failed; retaining last loaded model")
            await asyncio.sleep(10)

    task = asyncio.create_task(keep_fresh())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        service.executor.shutdown(wait=True)


app = FastAPI(title="NYC Yellow Taxi Demand", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def http_metrics(request: Request, call_next):
    if request.url.path != "/predict":
        return await call_next(request)
    service = request.app.state.service
    started = monotonic()
    service.add("requests")
    try:
        response = await call_next(request)
    except Exception:
        service.observe(started, 500)
        raise
    service.observe(started, response.status_code)
    return response


@app.get("/health")
def health(request: Request):
    state = request.app.state.service.state
    if state is None:
        raise HTTPException(503, "Forecast service initializing")
    manifest, _, champion, candidate, _ = state
    return manifest | {
        "champion": champion[0],
        "candidate": candidate.status() if candidate else None,
    }


@app.get("/metrics")
def metrics(request: Request):
    return request.app.state.service.metrics()


@app.post("/predict")
def forecast(payload: PredictRequest, request: Request):
    service = request.app.state.service
    state = service.state
    if state is None:
        raise HTTPException(503, "Forecast service initializing")
    manifest, feast, champion, candidate, slots = state
    issue = manifest["issue_date"]
    if payload.issue_date is not None and payload.issue_date.isoformat() != issue:
        raise HTTPException(404, "Requested issue date is not materialized")
    if payload.slot is not None and payload.slot not in slots:
        raise HTTPException(422, "Slot falls in the spring daylight-saving gap")
    available = [payload.slot] if payload.slot is not None else list(slots)
    try:
        # Feast's SQLite provider reuses a connection across reads.
        with service.feature_read_lock:
            matrix = store.online(feast, available, manifest["cutoff"])
        baseline = predict(champion[1], matrix)
    except LookupError as exc:
        LOG.warning("Feature lookup for %s failed: %s", issue, exc)
        raise HTTPException(503, "Feature snapshot not available") from exc
    except Exception as exc:
        LOG.exception("Champion inference failed")
        raise HTTPException(503, "Forecast temporarily unavailable") from exc
    values, version = baseline, champion[0]
    served_by = "champion"
    if candidate and not candidate.disabled:
        if is_canary(payload.request_id):
            trial = candidate.evaluate(matrix, baseline, shadow=False)
            if trial is not None:
                values, version = trial, candidate.version
                served_by = "canary"
        else:
            service.shadow(candidate, matrix, baseline)
    return {
        "issue_date": issue,
        "timezone": str(NY),
        "request_id": payload.request_id,
        "model_version": version,
        "served_by": served_by,
        "forecast": [
            {"slot": slot, "local_hour": slots[slot], "trips": float(value)}
            for slot, value in zip(available, values)
        ],
    }

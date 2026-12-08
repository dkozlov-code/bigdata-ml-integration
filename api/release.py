import hashlib
import logging
from collections import deque
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from training.evaluation import P95_LIMIT_MS
from training.reporting import write_json

LOG = logging.getLogger(__name__)


def is_canary(request_id: str) -> bool:
    bucket = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:4], "big") % 100
    return bucket < 5


def predict(model, matrix):
    results = np.asarray(model.predict(matrix), dtype=float).reshape(-1)
    if len(results) != len(matrix) or not np.isfinite(results).all() or (results < 0).any():
        raise ValueError("Invalid candidate predictions")
    return results


class Canary:
    """Keep the champion warm and disable the candidate when guardrails fail."""

    def __init__(self, path: Path, version: str, model):
        self.marker = path / f"rollback-{version}.json"
        self.version = version
        self.model = model
        self.samples = deque(maxlen=100)
        self.lock = Lock()
        self.disabled = self.marker.exists()
        self.canary_count = 0
        self.shadow_count = 0

    def evaluate(self, matrix, champion, *, shadow):
        if self.disabled:
            return None
        start = perf_counter()
        try:
            results = predict(self.model, matrix)
        except Exception:
            LOG.exception("Candidate %s failed; champion remains active", self.version)
            self.rollback("prediction error")
            return None
        elapsed = (perf_counter() - start) * 1000
        disagreement = float(np.mean(np.abs(results - champion) / np.maximum(champion, 1)))
        reason = None
        with self.lock:
            self.samples.append((elapsed, disagreement))
            if shadow:
                self.shadow_count += 1
            else:
                self.canary_count += 1
            if len(self.samples) >= 30:
                durations, differences = np.array(self.samples).T
                if np.percentile(durations, 95) > P95_LIMIT_MS:
                    reason = "candidate p95 exceeds latency budget"
                elif np.mean(differences) > 0.35:
                    reason = "candidate diverges from champion"
        if reason:
            self.rollback(reason)
        return None if self.disabled else results

    def rollback(self, reason):
        with self.lock:
            if not self.disabled:
                self.disabled = True
                write_json(self.marker, {"version": self.version, "reason": reason})

    def status(self):
        with self.lock:
            return {
                "version": self.version,
                "disabled": self.disabled,
                "shadow": self.shadow_count,
                "canary": self.canary_count,
                "window_size": len(self.samples),
            }

"""Feast access shared by batch, replay and serving."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore

from feature_repo.features import demand_view, slot
from training.features import AS_OF, EVENT, FEATURES, REFERENCES, SLOTS, VIEW

DEFINITIONS = Path(__file__).resolve().parents[1] / "feature_repo"
SOURCE_COLUMNS = [SLOTS, EVENT, *FEATURES, AS_OF]


def setup(path: Path, snapshots: pd.DataFrame) -> FeatureStore:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    for name in ("feature_store.yaml", "features.py"):
        shutil.copyfile(DEFINITIONS / name, path / name)
    tmp = path / "snapshots.tmp"
    snapshots[SOURCE_COLUMNS].to_parquet(tmp, index=False)
    tmp.replace(path / "snapshots.parquet")
    store = FeatureStore(repo_path=str(path))
    store.apply([slot, demand_view(path / "snapshots.parquet")])
    return store


def historical(store: FeatureStore, examples: pd.DataFrame) -> pd.DataFrame:
    keys = [SLOTS, EVENT]
    request = examples[keys].copy()
    result = store.get_historical_features(entity_df=request, features=REFERENCES).to_df()
    if (
        result[AS_OF].isna().any()
        or not (result[EVENT].astype("int64") // 10**9 == result[AS_OF]).all()
    ):
        raise ValueError("Missing or stale Feast point-in-time join")
    labels = examples.drop(columns=[*FEATURES, AS_OF])
    return labels.merge(result, on=keys, validate="one_to_one").sort_values(
        ["issue_date", SLOTS], ignore_index=True
    )


def push(store: FeatureStore, day: pd.DataFrame):
    store.write_to_online_store(VIEW, day[SOURCE_COLUMNS])


def online(store: FeatureStore, slots: list[int], expected_cutoff: int) -> pd.DataFrame:
    result = store.get_online_features(
        features=REFERENCES, entity_rows=[{SLOTS: slot} for slot in slots]
    ).to_dict()
    if result[SLOTS] != slots or result[AS_OF] != [expected_cutoff] * len(slots):
        raise LookupError("Feature snapshot unavailable for the requested cutoff")
    return pd.DataFrame(
        {name: result[name] for name in FEATURES}, index=pd.Index(slots, name=SLOTS), dtype=float
    )


def verify(store: FeatureStore, direct: pd.DataFrame, offline: pd.DataFrame) -> int:
    slots = direct[SLOTS].tolist()
    matrix = direct[FEATURES].to_numpy(dtype=float)
    np.testing.assert_allclose(
        offline.set_index(SLOTS).loc[slots, FEATURES], matrix, equal_nan=True
    )
    np.testing.assert_allclose(
        online(store, slots, int(direct[AS_OF].iloc[0])), matrix, equal_nan=True
    )
    return len(slots) * len(FEATURES)

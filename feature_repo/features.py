from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64
from feast.value_type import ValueType

from training.features import AS_OF, EVENT, FEATURES, SLOTS, VIEW

slot = Entity(name="forecast_slot", join_keys=[SLOTS], value_type=ValueType.INT64)


def demand_view(path: Path) -> FeatureView:
    return FeatureView(
        name=VIEW,
        entities=[slot],
        ttl=timedelta(days=2),
        schema=[
            *(Field(name=name, dtype=Float64) for name in FEATURES),
            Field(name=AS_OF, dtype=Int64),
        ],
        source=FileSource(
            name="taxi_snapshot_parquet", path=str(path.resolve()), timestamp_field=EVENT
        ),
        online=True,
    )


demand = demand_view(Path(__file__).with_name("snapshots.parquet"))

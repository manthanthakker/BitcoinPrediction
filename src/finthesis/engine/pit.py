"""Shared fail-closed point-in-time snapshot and feature composition helpers."""

from datetime import datetime
from math import isfinite

from ..core.contracts import (
    DataRequest, DatasetProvider, DatasetSnapshot, Feature, FeatureBatch,
    Observation, ObservationContext,
)


def _validate_values(row: Observation, error_type: type[ValueError]) -> None:
    if not row.values:
        raise error_type("Observation values cannot be empty")
    for name, value in row.values.items():
        try:
            valid = (isinstance(name, str) and bool(name.strip())
                     and type(value) in (int, float) and isfinite(value))
        except OverflowError:
            valid = False
        if not valid:
            raise error_type("Expected finite numeric observation/feature fields")


def fetch_snapshot(provider: DatasetProvider, request: DataRequest, closes: tuple[datetime, ...],
                   *, complete: bool = True, error_type: type[ValueError] = ValueError
                   ) -> tuple[DatasetSnapshot, dict[tuple[str, datetime], Observation]]:
    try:
        snapshot = provider.snapshot(request)
    except ValueError as error:
        raise error_type(f"Dataset snapshot rejected at {request.as_of.isoformat()}: {error}") from error
    return snapshot, snapshot_rows(snapshot, request, closes, complete=complete, error_type=error_type)


def snapshot_rows(snapshot: DatasetSnapshot, request: DataRequest, closes: tuple[datetime, ...],
                  *, complete: bool = True, error_type: type[ValueError] = ValueError
                  ) -> dict[tuple[str, datetime], Observation]:
    """Validate exact request scope, schedule, unique finite PIT rows.

    complete=False is for label evidence only, where unsettled endpoints may
    remain pending; feature origin snapshots must always be complete.
    """
    if not isinstance(snapshot, DatasetSnapshot):
        raise error_type("Expected DatasetSnapshot")
    returned = snapshot.request
    if (set(returned.assets), returned.start, returned.end, returned.as_of, returned.calendar) != (
        set(request.assets), request.start, request.end, request.as_of, request.calendar,
    ):
        raise error_type("Dataset snapshot request differs from requested cutoff or scope")
    expected = {(asset, close) for asset in request.assets for close in closes}
    rows: dict[tuple[str, datetime], Observation] = {}
    for row in snapshot.observations:
        key = (row.asset, row.observed_at)
        if key not in expected:
            raise error_type("Observation outside requested trading schedule")
        if key in rows:
            raise error_type("Duplicate observation")
        if row.available_at > request.as_of:
            raise error_type("Observation unavailable at decision")
        _validate_values(row, error_type)
        rows[key] = row
    missing = sorted(expected - rows.keys())
    if missing and complete:
        asset, close = missing[0]
        raise error_type(f"Missing or unavailable scheduled observation: {asset} {close.isoformat()}")
    return rows


def _ordered(rows: dict[tuple[str, datetime], Observation]) -> tuple[Observation, ...]:
    return tuple(row for _, row in sorted(rows.items(), key=lambda pair: (pair[0][1], pair[0][0])))


def compose_features(rows: dict[tuple[str, datetime], Observation],
                     features: tuple[Feature, ...], decision: datetime, *,
                     error_type: type[ValueError] = ValueError) -> FeatureBatch:
    """Compose feature rows on identical observation keys; no silent overwrite."""
    rows = dict(rows)  # Never mutate the originating snapshot index.
    for feature in features:
        batch = feature.transform(ObservationContext(decision, _ordered(rows)))
        if not isinstance(batch, FeatureBatch):
            raise error_type("Expected FeatureBatch")
        seen: set[tuple[str, datetime]] = set()
        for derived in batch.rows:
            key = (derived.asset, derived.observed_at)
            if key not in rows:
                raise error_type("Feature emitted unknown asset or observation timestamp")
            if key in seen:
                raise error_type("Feature emitted duplicate observation key")
            seen.add(key)
            source = rows[key]
            if not source.available_at <= derived.available_at <= decision:
                raise error_type("Feature availability precedes input or follows decision")
            _validate_values(derived, error_type)
            combined = dict(source.values)
            for field, value in derived.values.items():
                if field in combined and combined[field] != value:
                    raise error_type(f"Conflicting feature field {field!r}")
                # Exact repeated raw values (e.g. VolumeSMA includes volume)
                # are safe and collapse to one row/field.
                combined[field] = value
            rows[key] = Observation(source.asset, source.observed_at,
                                    max(source.available_at, derived.available_at), combined)
    return FeatureBatch(_ordered(rows))

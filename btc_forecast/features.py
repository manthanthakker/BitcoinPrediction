"""Point-in-time feature blocks; no network calls and no inferred publication by default."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .external_data import load_cached
from .technical import ResearchDataset

DAY = pd.Timedelta(days=1)
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class FeatureBlock:
    name: str
    observations: pd.DataFrame
    fields: tuple[str, ...]
    provenance: dict
    max_age_days: int = 3
    missing: str = "raise"  # 'zero' is explicit neutral encoding, not implicit imputation.


def _times(values):
    return pd.to_datetime(values, utc=True, format="mixed", errors="raise")


def validate_block(block):
    if not NAME.fullmatch(block.name) or not block.fields or len(set(block.fields)) != len(block.fields):
        raise ValueError("Invalid feature block name or fields")
    if any(not NAME.fullmatch(name) or name in {"observed_at", "available_at", "has_observation"} for name in block.fields):
        raise ValueError("Invalid feature field name")
    if block.missing not in {"raise", "zero", "drop"} or not isinstance(block.max_age_days,int) or block.max_age_days < 0:
        raise ValueError("Invalid feature availability policy")
    frame = block.observations.loc[:, ["observed_at", "available_at", *block.fields]].copy()
    frame["observed_at"] = _times(frame.observed_at)
    frame["available_at"] = _times(frame.available_at)
    if frame[["observed_at","available_at"]].isna().any().any() or (frame.available_at < frame.observed_at).any():
        raise ValueError("Feature publication cannot precede observation")
    if frame.duplicated(["observed_at","available_at"]).any():
        raise ValueError("Duplicate feature observation/revision")
    frame[list(block.fields)] = frame[list(block.fields)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[list(block.fields)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite feature values")
    return frame.sort_values(["available_at","observed_at"])


def asof_features(origins, block):
    """Use latest observation known by each completed daily bar's UTC close.

    A late revision of an older observation cannot overwrite a newer observation.
    Revisions of the current observation become visible only at their own publication.
    """
    origins = pd.DatetimeIndex(_times(origins))
    if origins.has_duplicates or not origins.is_monotonic_increasing or not (origins==origins.normalize()).all():
        raise ValueError("Feature origins must be sorted unique UTC days")
    events = validate_block(block).itertuples(index=False, name=None)
    candidate = next(events, None)
    latest = None
    rows = []
    for origin in origins:
        cutoff = origin + DAY
        while candidate is not None and candidate[1] <= cutoff:
            if latest is None or candidate[0] >= latest[0]:
                latest = candidate
            candidate = next(events, None)
        if latest is not None and cutoff-latest[0] <= pd.Timedelta(days=block.max_age_days):
            rows.append([*latest[2:],1.])
        elif block.missing == "zero":
            rows.append([*[0.]*len(block.fields),0.])
        else:
            rows.append([*[np.nan]*len(block.fields),0.])
    names = [f"{block.name}__{field}" for field in (*block.fields,"has_observation")]
    result = pd.DataFrame(rows, index=origins, columns=names, dtype=float)
    if block.missing=="raise" and result.isna().any().any():
        raise ValueError(f"Missing/stale as-of observations for {block.name}")
    return result


def augment_dataset(dataset, blocks):
    features = dataset.features.copy()
    for block in blocks:
        addition = asof_features(features.index,block)
        if set(addition.columns)&set(features.columns):
            raise ValueError("Duplicate feature namespace")
        features = features.join(addition)
    features=features.dropna()
    if features.empty:
        raise ValueError("No complete feature rows")
    return ResearchDataset(features,dataset.labels.loc[dataset.labels.index.intersection(features.index)],
                           dataset.close.loc[features.index])


def _availability(frame, lag_days):
    # CSV has explicit availability or explicit conservative assumption, never silent.
    if "available_at" not in frame:
        if not isinstance(lag_days,int) or lag_days<1:
            raise ValueError("Supply available_at or an explicit lag_days >= 1")
        frame["available_at"] = _times(frame.observed_at) + pd.Timedelta(days=lag_days)
        return "assumed lag; not verified vintage data"
    if lag_days is not None:
        raise ValueError("Do not specify lag_days with explicit available_at")
    return "provided publication timestamps; not independently audited"


def csv_feature_block(name,path,fields,*,lag_days=None,max_age_days=3,missing="raise"):
    path=Path(path)
    raw=path.read_bytes()
    import io
    frame=pd.read_csv(io.BytesIO(raw))
    availability=_availability(frame,lag_days)
    return FeatureBlock(name,frame,tuple(fields),{"source":"private local CSV","sha256":hashlib.sha256(raw).hexdigest(),
                        "availability":availability,"lag_days":lag_days},max_age_days,missing)


def external_feature_block(name,key,root,fields,*,lag_days,max_age_days=3,missing="raise",allow_gaps=False):
    frame,manifest=load_cached(key,root,allow_gaps=allow_gaps)
    frame=frame.reset_index().rename(columns={"timestamp":"observed_at"})
    availability=_availability(frame,lag_days)
    return FeatureBlock(name,frame,tuple(fields),{"source":key,"source_manifest":manifest["processed"]["sha256"],
                          "availability":availability,"lag_days":lag_days,
                          "publication_note":manifest["source"]["publication_note"]},max_age_days,missing)

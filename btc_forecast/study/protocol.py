"""Immutable protocol, horizon-purged nested dates, and causal regime labels."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..experiment import canonical,digest
DAY=pd.Timedelta(days=1)
MODELS=("persistence","xgboost","chronos2","chronos2_lora")
GROUPS=("A","B","C")

def day(value):
    d=pd.Timestamp(value)
    d=d.tz_localize("UTC") if d.tzinfo is None else d.tz_convert("UTC")
    if d!=d.normalize(): raise ValueError("Expected UTC calendar day")
    return d

def load_protocol(path):
    p=json.loads(Path(path).read_text())
    return validate_protocol(p)

def validate_protocol(p):
    expected={"protocol_id","retrospective_origin_start","retrospective_origin_end","prospective_origin_start",
              "prospective_origins","outer_days","inner_days","inner_folds","minimum_train_days",
              "horizons","seeds","candidates","prospective_candidates","lora_steps","lora_validation_days",
              "fee_bps","slippage_bps","block_days","bootstrap_repeats","alpha","minimum_effect","purpose"}
    if set(p)!=expected: raise ValueError("Protocol schema mismatch")
    if not p["horizons"] or len(set(p["horizons"]))!=len(p["horizons"]) or set(p["horizons"])-{1,7}: raise ValueError("Invalid horizons")
    start,end,future=map(day,(p["retrospective_origin_start"],p["retrospective_origin_end"],p["prospective_origin_start"]))
    if not start<=end or future<=end+max(p["horizons"])*DAY: raise ValueError("Retrospective targets must precede prospective origins")
    for key in ("outer_days","inner_days","inner_folds","minimum_train_days","prospective_origins","lora_steps","lora_validation_days","block_days","bootstrap_repeats"):
        if type(p[key]) is not int or p[key]<1: raise ValueError("Invalid protocol count: "+key)
    if p["block_days"]<max(p["horizons"]) or p["bootstrap_repeats"]<100 or p["inner_folds"]<2: raise ValueError("Insufficient dependence-aware evaluation")
    if p["minimum_train_days"]<180 or p["lora_validation_days"]<14 or p["inner_days"]<max(p["horizons"]): raise ValueError("Insufficient training/validation")
    if p["prospective_origins"]<2*p["block_days"]: raise ValueError("Insufficient prospective observations")
    if not all(type(s) is int and 0<=s<2**32 for s in p["seeds"]) or len(set(p["seeds"]))!=len(p["seeds"]) or len(p["seeds"])<2: raise ValueError("Use distinct stochastic seeds")
    if not 0<p["alpha"]<1 or not 0<=p["minimum_effect"]<1 or not all(np.isfinite(p[k]) and 0<=p[k]<10000 for k in ("fee_bps","slippage_bps")):
        raise ValueError("Invalid thresholds")
    if set(p["candidates"])!=set(MODELS) or set(p["prospective_candidates"])!=set(MODELS): raise ValueError("Include all preregistered model families")
    for m,gs in p["candidates"].items():
        if not gs or len(set(gs))!=len(gs) or set(gs)-set(GROUPS) or p["prospective_candidates"][m] not in gs: raise ValueError("Invalid candidate selection")
        if m=="persistence" and gs!=["A"]: raise ValueError("Persistence does not consume covariates")
    if p["purpose"] not in {"research","smoke"}: raise ValueError("Specify research or smoke purpose")
    return p

def protocol_hash(p): return digest(canonical(validate_protocol(p)))

@dataclass(frozen=True)
class Fold:
    start: pd.Timestamp
    end: pd.Timestamp
    cutoff: pd.Timestamp
    def origins(self): return pd.date_range(self.start,self.end,freq="D")

def nested_folds(p,h):
    """Cutoff is completed origin-day bar; all inner labels settled by outer cutoff.
    Use strict < outer start for selection to avoid using the first outer origin's close
    for hyperparameter selection; test origin labels begin h days after outer start.
    """
    start,end=map(day,(p["retrospective_origin_start"],p["retrospective_origin_end"]))
    for outer_start in pd.date_range(start,end,freq=f'{p["outer_days"]}D'):
        outer_end=min(end,outer_start+(p["outer_days"]-1)*DAY)
        last_inner=outer_start-(h+1)*DAY
        inner_start=last_inner-(p["inner_days"]*p["inner_folds"]-1)*DAY
        inner=[]
        for i in range(p["inner_folds"]):
            a=inner_start+i*p["inner_days"]*DAY
            b=a+(p["inner_days"]-1)*DAY
            inner.append(Fold(a,b,a-DAY))
        yield Fold(outer_start,outer_end,outer_start-DAY),tuple(inner)

def regimes(bars):
    """Origin-known 30-day trend and 30-day annualized volatility; fixed thresholds."""
    log=np.log(bars.Close)
    trend=log.diff(30); vol=log.diff().rolling(30).std(ddof=0)*np.sqrt(365)
    return pd.DataFrame({"trend":np.select([trend>.10,trend<-.10],["bull","bear"],default="sideways"),
                         "volatility":np.where(vol>=.80,"high-volatility","normal-volatility"),
                         "trend_30d":trend,"volatility_30d":vol},index=bars.index).dropna()

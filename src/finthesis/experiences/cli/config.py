"""Bounded versioned JSON/YAML input and explicit typed policy decoding."""
from dataclasses import dataclass
from datetime import datetime,timedelta
import json
from math import isfinite
from pathlib import Path

from ...sdk import ArtifactRef, BacktestPolicy, EvaluationPolicy, ResearchSpec
from ...engine.backtest.accounting import AccountingConfig
from ...engine.backtest.metrics import Annualization
from ...engine.backtest.replay import ReplayConfig, TradingSession

MAX_CONFIG_BYTES=4*1024*1024


def _unique(pairs):
    result={}
    for key,value in pairs:
        if not isinstance(key,str) or key in result:
            raise ValueError("Duplicate or non-string configuration key")
        result[key]=value
    return result


def _invalid_constant(_):
    raise ValueError("Nonfinite configuration number")


def _yaml(data):
    try:
        import yaml
    except ImportError as error:
        raise ValueError("YAML requires optional PyYAML; JSON needs no dependency") from error

    class StrictLoader(yaml.SafeLoader):
        def compose_node(self,parent,index):
            event=self.peek_event()
            if isinstance(event,yaml.AliasEvent) or getattr(event,"anchor",None) is not None:
                raise ValueError("YAML aliases and anchors are not supported")
            return super().compose_node(parent,index)

    # Preserve timestamp strings, reject other non-JSON values below.
    StrictLoader.yaml_implicit_resolvers={
        key:[(tag,regex) for tag,regex in entries if tag!="tag:yaml.org,2002:timestamp"]
        for key,entries in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    def mapping(loader,node):
        return _unique(loader.construct_pairs(node,deep=True))
    StrictLoader.add_constructor("tag:yaml.org,2002:map",mapping)
    try:
        return yaml.load(data,Loader=StrictLoader)
    except yaml.YAMLError as error:
        raise ValueError("Invalid safe YAML configuration") from error


def _json_values(value,depth=0):
    if depth>64:
        raise ValueError("Configuration nesting exceeds 64 levels")
    if isinstance(value,dict):
        for key,item in value.items():
            if not isinstance(key,str):
                raise ValueError("Configuration keys must be strings")
            _json_values(item,depth+1)
    elif isinstance(value,list):
        for item in value:
            _json_values(item,depth+1)
    elif value is None or type(value) in (str,bool,int):
        return
    elif type(value) is float and isfinite(value):
        return
    else:
        raise ValueError("Configuration must contain finite JSON-compatible values")


def read_payload(path):
    path=Path(path)
    with path.open("rb") as stream:
        raw=stream.read(MAX_CONFIG_BYTES+1)
    if len(raw)>MAX_CONFIG_BYTES:
        raise ValueError("Configuration exceeds 4 MiB limit")
    try:
        data=raw.decode("utf-8")
        if path.suffix.lower() in (".yaml",".yml"):
            value=_yaml(data)
        elif path.suffix.lower()==".json":
            value=json.loads(data,object_pairs_hook=_unique,parse_constant=_invalid_constant)
        else:
            raise ValueError("Configuration extension must be .json, .yaml or .yml")
        _json_values(value)
    except (RecursionError,OverflowError,UnicodeError) as error:
        raise ValueError("Invalid configuration structure") from error
    return value


def read_document(path):
    value=read_payload(path)
    if not isinstance(value,dict):
        raise ValueError("Expected a configuration object")
    return value


def _instant(value):
    if not isinstance(value,str):
        raise ValueError("Timestamp must be an ISO-8601 string")
    parsed=datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("Timestamp must have a timezone")
    return parsed


def _duration(value):
    if (not isinstance(value,dict) or set(value)!={"days","seconds","microseconds"}
            or any(type(item) is not int for item in value.values())):
        raise ValueError("Duration must be a canonical timedelta object")
    result=timedelta(**value)
    if value!={"days":result.days,"seconds":result.seconds,"microseconds":result.microseconds}:
        raise ValueError("Noncanonical duration")
    return result


def backtest_policy(value):
    if not isinstance(value,dict):
        raise ValueError("Backtest policy must be an object")
    raw=dict(value)
    replay=dict(raw["replay"])
    for name in ("warmup_start","start","end","as_of"):
        replay[name]=_instant(replay[name])
    replay["sessions"]=tuple(TradingSession(**{key:_instant(item) for key,item in row.items()})
                              for row in replay["sessions"])
    if "decision_delay" in replay:
        replay["decision_delay"]=_duration(replay["decision_delay"])
    raw["replay"]=ReplayConfig(**replay)
    accounting=dict(raw["accounting"])
    accounting["as_of"]=_instant(accounting["as_of"])
    raw["accounting"]=AccountingConfig(**accounting)
    raw["annualization"]=Annualization(**raw["annualization"])
    return BacktestPolicy(**raw)


@dataclass(frozen=True)
class RunConfig:
    spec: ResearchSpec
    bindings: dict[str,ArtifactRef]
    backtest_policies: dict[str,BacktestPolicy]
    evaluation_policy: EvaluationPolicy|None

    @classmethod
    def from_document(cls,raw):
        if not isinstance(raw,dict):
            raise ValueError("Expected versioned spec or run configuration")
        # A bare ResearchSpec is already independently versioned.
        if "kind" in raw:
            return cls(ResearchSpec.from_dict(raw),{},{},None)
        if (set(raw)-{"schema_version","spec","bindings","backtest_policies","evaluation_policy"}
                or type(raw.get("schema_version")) is not int or raw["schema_version"]!=1
                or "spec" not in raw):
            raise ValueError("Expected version 1 run configuration")
        binding_raw=raw.get("bindings",{})
        policies_raw=raw.get("backtest_policies",{})
        if not isinstance(binding_raw,dict) or not isinstance(policies_raw,dict):
            raise ValueError("Bindings and policies must be named mappings")
        policy=raw.get("evaluation_policy")
        return cls(ResearchSpec.from_dict(raw["spec"]),
                   {key:ArtifactRef(**value) for key,value in binding_raw.items()},
                   {key:backtest_policy(value) for key,value in policies_raw.items()},
                   EvaluationPolicy(**policy) if policy is not None else None)

    @classmethod
    def read(cls,path):
        return cls.from_document(read_document(path))

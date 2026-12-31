"""Immutable preregistration contracts, independent of execution and storage."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from typing import Literal

from .research_spec import HypothesisPlan, ResearchSpec


def _digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _utc(value):
    if isinstance(value,str):
        value=datetime.fromisoformat(value)
    if not isinstance(value,datetime) or value.utcoffset() is None:
        raise ValueError("Expected aware timestamp")
    return value.astimezone(timezone.utc)


def _iso(value):
    return value.isoformat().replace("+00:00","Z")


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


@dataclass(frozen=True, order=True)
class CohortKey:
    asset: str
    origin_at: datetime
    target_end: datetime

    def __post_init__(self):
        if not isinstance(self.asset,str) or not self.asset.strip():
            raise ValueError("Expected asset identity")
        for name in ("origin_at","target_end"):
            object.__setattr__(self,name,_utc(getattr(self,name)))
        if self.origin_at>=self.target_end:
            raise ValueError("Target must follow origin")

    def to_dict(self):
        return {"asset":self.asset,"origin_at":_iso(self.origin_at),"target_end":_iso(self.target_end)}


@dataclass(frozen=True)
class ArmRole:
    spec_sha256: str
    role: Literal["baseline","candidate","ablation","placebo"]
    label: str

    def __post_init__(self):
        if (not _digest(self.spec_sha256) or self.role not in ("baseline","candidate","ablation","placebo")
                or not isinstance(self.label,str) or not self.label.strip()):
            raise ValueError("Invalid preregistered arm")


@dataclass(frozen=True)
class ArmExecution:
    """Exact planned execution identity; no runtime data embedded."""
    spec_sha256: str
    run_id: str
    plan_sha256: str
    code_sha256: str
    scope: str

    def __post_init__(self):
        if (not all(_digest(value) for value in (self.spec_sha256,self.run_id,self.plan_sha256,self.code_sha256))
                or not isinstance(self.scope,str) or not self.scope.strip()):
            raise ValueError("Invalid preregistered execution identity")


@dataclass(frozen=True)
class HypothesisProtocol:
    spec: ResearchSpec
    plan_sha256: str
    arms: tuple[ArmRole,...]
    executions: tuple[ArmExecution,...]
    cohort: tuple[CohortKey,...]
    frozen_at: datetime
    evaluation_policy_sha256: str | None = None
    minimum_matched_fraction: float = 1.
    require_interval: bool = True
    schema_version: int = 1
    attempt_policy: Literal["first_terminal"] = "first_terminal"

    def __post_init__(self):
        if (type(self.schema_version) is not int or self.schema_version!=1
                or self.attempt_policy!="first_terminal"
                or not isinstance(self.spec,ResearchSpec) or not isinstance(self.spec.plan,HypothesisPlan)
                or not _digest(self.plan_sha256)):
            raise ValueError("Expected versioned hypothesis protocol")
        arms=tuple(self.arms)
        executions=tuple(self.executions)
        cohort=tuple(self.cohort)
        plan=self.spec.plan
        expected=tuple(spec.fingerprint() for spec in plan.benchmark.experiments)
        if (any(not isinstance(arm,ArmRole) for arm in arms)
                or tuple(arm.spec_sha256 for arm in arms)!=expected
                or len({arm.label for arm in arms})!=len(arms)
                or [arm.spec_sha256 for arm in arms if arm.role=="baseline"]!=[plan.benchmark.baseline]
                or [arm.spec_sha256 for arm in arms if arm.role=="candidate"]!=[plan.candidate]):
            raise ValueError("Roles must cover ordered arms with exactly the frozen baseline and candidate")
        if (any(not isinstance(item,ArmExecution) for item in executions)
                or tuple(item.spec_sha256 for item in executions)!=expected
                or len({(item.run_id,item.scope) for item in executions})!=len(executions)):
            raise ValueError("Exact execution identities must cover each arm")
        if (not cohort or any(not isinstance(key,CohortKey) for key in cohort)
                or len(set(cohort))!=len(cohort) or any(key.origin_at>self.spec.as_of for key in cohort)):
            raise ValueError("Expected unique nonempty cohort before cutoff")
        if (isinstance(self.minimum_matched_fraction,bool)
                or not isinstance(self.minimum_matched_fraction,(int,float))
                or not isfinite(self.minimum_matched_fraction)
                or not 0<self.minimum_matched_fraction<=1 or type(self.require_interval) is not bool):
            raise ValueError("Invalid preregistered evidence threshold")
        leaf=plan.benchmark.experiments[0].plan
        if getattr(leaf,"evidence_kind",None)=="forecast" and not _digest(self.evaluation_policy_sha256):
            raise ValueError("Forecast hypotheses require exact frozen evaluation policy")
        if self.evaluation_policy_sha256 is not None and not _digest(self.evaluation_policy_sha256):
            raise ValueError("Invalid evaluation policy identity")
        object.__setattr__(self,"arms",arms)
        object.__setattr__(self,"executions",executions)
        object.__setattr__(self,"cohort",tuple(sorted(cohort)))
        object.__setattr__(self,"frozen_at",_utc(self.frozen_at))
        object.__setattr__(self,"minimum_matched_fraction",float(self.minimum_matched_fraction))

    def to_dict(self):
        return {"schema_version":self.schema_version,"attempt_policy":self.attempt_policy,"spec":self.spec.to_dict(include_metadata=False),
                "plan_sha256":self.plan_sha256,"arms":[dict(vars(arm)) for arm in self.arms],
                "executions":[dict(vars(item)) for item in self.executions],
                "cohort":[key.to_dict() for key in self.cohort],"frozen_at":_iso(self.frozen_at),
                "evaluation_policy_sha256":self.evaluation_policy_sha256,
                "minimum_matched_fraction":self.minimum_matched_fraction,"require_interval":self.require_interval}

    def fingerprint(self):
        return sha256(_canonical(self.to_dict())).hexdigest()

    @classmethod
    def from_dict(cls,value):
        value=dict(value)
        value["spec"]=ResearchSpec.from_dict(value["spec"])
        value["arms"]=tuple(ArmRole(**item) for item in value["arms"])
        value["executions"]=tuple(ArmExecution(**item) for item in value["executions"])
        value["cohort"]=tuple(CohortKey(**item) for item in value["cohort"])
        return cls(**value)

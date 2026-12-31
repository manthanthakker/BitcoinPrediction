"""Feature scaffold: a scalar transformation at the original observed time."""
from math import isfinite
from dataclasses import dataclass
from typing import ClassVar

from finthesis.core.contracts import ComponentManifest,FeatureBatch,Observation,ObservationContext
from finthesis.core.registry import Compatibility,ComponentDescriptor,Parameter

MANIFEST=ComponentManifest("template/scaled-close","feature","0.1.0","Multiply close by a declared scale","MIT",
                           ("point-in-time","multi-asset"))


@dataclass(frozen=True)
class ScaledClose:
    scale: float=2.
    manifest: ClassVar[ComponentManifest]=MANIFEST
    def __post_init__(self):
        if isinstance(self.scale,bool) or not isinstance(self.scale,(int,float)) or not isfinite(self.scale) or self.scale<=0:
            raise ValueError("Scale must be positive and finite")

    def transform(self,context: ObservationContext)->FeatureBatch:
        rows=[]
        for row in context.observations:
            value=row.values.get("close")
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not isfinite(value) or value<=0:
                raise ValueError("Expected finite positive close")
            scaled=value*self.scale
            if not isfinite(scaled):
                raise ValueError("Scaled close is not finite")
            rows.append(Observation(row.asset,row.observed_at,row.available_at,{"scaled_close":scaled}))
        return FeatureBatch(tuple(rows))


DESCRIPTOR=ComponentDescriptor(MANIFEST,"templates.finthesis_plugin.feature:ScaledClose",
    (Parameter("scale","number",default=2.,exclusive_minimum=0),),
    compatibility=Compatibility(required_fields=("close",),provided_fields=("scaled_close",)))

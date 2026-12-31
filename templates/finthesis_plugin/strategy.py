"""Strategy scaffold: target simulated exposure, never an order."""
from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from finthesis.core.contracts import ComponentManifest,DecisionContext,Signal
from finthesis.core.registry import Compatibility,ComponentDescriptor,Parameter

MANIFEST=ComponentManifest("template/fixed-exposure","strategy","0.1.0","Fixed target exposure","MIT",
                           ("point-in-time","single-asset","long-cash"))


@dataclass(frozen=True)
class FixedExposure:
    asset: str
    target_weight: float=.5
    manifest: ClassVar[ComponentManifest]=MANIFEST
    def __post_init__(self):
        if (not isinstance(self.asset,str) or not self.asset.strip() or isinstance(self.target_weight,bool)
                or not isinstance(self.target_weight,(int,float)) or not isfinite(self.target_weight)
                or not 0<=self.target_weight<=1):
            raise ValueError("Expected asset and target weight in [0,1]")

    def signal(self,context: DecisionContext)->tuple[Signal,...]:
        if not any(row.asset==self.asset for row in context.features.rows):
            raise ValueError("Asset not observed")
        return (Signal(self.asset,context.decision_at,float(self.target_weight)),)


DESCRIPTOR=ComponentDescriptor(MANIFEST,"templates.finthesis_plugin.strategy:FixedExposure",
    (Parameter("asset","string",required=True),Parameter("target_weight","number",default=.5,minimum=0,maximum=1)),
    compatibility=Compatibility(asset_parameter="asset"))

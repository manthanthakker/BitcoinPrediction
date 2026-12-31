"""Model scaffold: inference-only baseline; no implicit training or downloads."""
from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from finthesis.core.contracts import ComponentManifest,InferenceContext,Prediction,PredictionBatch
from finthesis.core.registry import Compatibility,ComponentDescriptor,Parameter

MANIFEST=ComponentManifest("template/constant-return","model","0.1.0","Fixed log-return forecast","MIT",
                           ("point","inference-only"))


@dataclass(frozen=True)
class ConstantReturn:
    value: float=0.
    manifest: ClassVar[ComponentManifest]=MANIFEST
    def __post_init__(self):
        if isinstance(self.value,bool) or not isinstance(self.value,(int,float)) or not isfinite(self.value):
            raise ValueError("Expected finite scalar forecast")

    def predict(self,state,context: InferenceContext)->PredictionBatch:
        if state is not None:
            raise ValueError("Inference-only model cannot accept a checkpoint")
        if ((context.task.request.target,context.task.output_kind)!=("finthesis/log-return","point")
                or not context.target_ends):
            raise ValueError("Expected explicit point log-return task and target ends")
        return PredictionBatch(tuple(Prediction(asset,context.origin_at,end,value=float(self.value))
                                     for asset,end in sorted(context.target_ends.items())))
        # Trainable models additionally implement fit(TrainingContext) and
        # a reviewed, versioned, safe checkpoint codec; see researcher notebook.


DESCRIPTOR=ComponentDescriptor(MANIFEST,"templates.finthesis_plugin.model:ConstantReturn",
    (Parameter("value","number",default=0.),),
    compatibility=Compatibility(task_outputs=("point",),supported_tasks=("finthesis/log-return",),
                                checkpoint="forbidden"))

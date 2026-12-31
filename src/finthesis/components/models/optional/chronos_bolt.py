"""CPU-only, offline pinned Chronos-Bolt Tiny close-to-close log-return adapter.

The external model forecasts positive price levels. Its median terminal level
is converted to a point log-return on the exact requested daily horizon.
No data fetching, fitting, arbitrary checkpoint deserialization or padding.
"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

from ....core.contracts import ComponentManifest, InferenceContext, Prediction, PredictionBatch
from ..baselines import ModelMetadata, finite_number

MODEL_REPOSITORY = "amazon/chronos-bolt-tiny"
MODEL_REVISION = "6904c2c38d12fb281d38cbf589c9171bfc050066"
MODEL_SHA256 = "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32"
# Canonical JSON hash calculated from the provider's unchanged config at this revision.
CONFIG_SHA256 = "3cfe95c0fdf64f859f1f033e48d3f3b02d39660c49ab1fe5be392e20897e93ef"
MODEL_PUBLICATION = datetime(2024,11,14,tzinfo=timezone.utc)  # conservative end of release day
WEIGHTS_LICENSE = "Apache-2.0"
DEPENDENCIES = ("chronos-forecasting==2.3.2","torch==2.6.0","transformers==4.57.6",
                "accelerate==1.12.0","huggingface-hub==0.36.0","safetensors==0.6.2")
DESCRIPTION = "Pinned offline Chronos-Bolt Tiny median close forecast; log-return point inference"
CAPABILITIES = ("point","inference-only","sequence-context","optional")


def _canonical_config(data: bytes) -> bytes:
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:
                raise ValueError("Duplicate model configuration key")
            result[key]=value
        return result
    config=json.loads(data,object_pairs_hook=unique)
    return json.dumps(config,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _verified_files(source: Path, destination: Path):
    """Copy and verify only the exact trusted config and safetensors bytes."""
    if not source.is_dir():
        raise ValueError("Explicit local checkpoint directory required")
    config=source/"config.json"
    weights=source/"model.safetensors"
    if not config.is_file() or not weights.is_file() or config.stat().st_size>16384 or weights.stat().st_size>40_000_000:
        raise ValueError("Expected local pinned config.json and model.safetensors")
    with config.open("rb") as stream:
        data=stream.read(16385)
    if len(data)>16384 or sha256(_canonical_config(data)).hexdigest()!=CONFIG_SHA256:
        raise ValueError("Pinned model configuration digest mismatch")
    (destination/"config.json").write_bytes(data)
    checksum=sha256()
    total=0
    with weights.open("rb") as original,(destination/"model.safetensors").open("wb") as output:
        while chunk:=original.read(1024*1024):
            total+=len(chunk)
            if total>40_000_000:
                raise ValueError("Model weights exceed pinned resource limit")
            checksum.update(chunk)
            output.write(chunk)
    if checksum.hexdigest()!=MODEL_SHA256:
        raise ValueError("Pinned model safetensors digest mismatch")


class _LocalBoltBackend:
    def __init__(self,checkpoint_path: str):
        # Verify exact installed runtime versions before any weight load.
        for requirement in DEPENDENCIES:
            package,expected=requirement.split("==")
            try:
                installed=version(package)
            except PackageNotFoundError as error:
                raise RuntimeError("Optional Chronos-Bolt runtime is not installed") from error
            if installed.split("+",1)[0]!=expected:
                raise RuntimeError(f"Optional runtime version differs: {package}")
        import torch
        from chronos import ChronosBoltPipeline
        self.torch=torch
        with TemporaryDirectory(prefix="finthesis-bolt-") as directory:
            _verified_files(Path(checkpoint_path),Path(directory))
            self.pipeline=ChronosBoltPipeline.from_pretrained(
                directory, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, device_map="cpu", torch_dtype=torch.float32)
        self.pipeline.model.eval()

    def predict_median(self,closes: tuple[float,...],horizon: int) -> tuple[float,...]:
        with self.torch.inference_mode():
            quantiles,_=self.pipeline.predict_quantiles(
                self.torch.tensor(closes,dtype=self.torch.float32),
                prediction_length=horizon,quantile_levels=[0.5],limit_prediction_length=True)
        if tuple(quantiles.shape)!=(1,horizon,1):
            raise ValueError("Unexpected Chronos-Bolt output shape")
        return tuple(float(value) for value in quantiles[0,:,0].tolist())


class ChronosBoltTiny:
    manifest: ClassVar[ComponentManifest]=ComponentManifest(
        "finthesis/chronos-bolt-tiny","model","0.1.0",DESCRIPTION,"MIT",CAPABILITIES,DEPENDENCIES)
    metadata=ModelMetadata(manifest,("close",),(("finthesis/log-return","point"),),fit_required=False)

    def __init__(self,checkpoint_path: str,context_length: int=64):
        if not isinstance(checkpoint_path,str) or not checkpoint_path.strip():
            raise ValueError("Explicit local checkpoint directory required")
        if type(context_length) is not int or not 16<=context_length<=2048:
            raise ValueError("Context length must be 16–2048 daily closes")
        self.checkpoint_path=checkpoint_path
        self.context_length=context_length
        self._backend=None

    def _load_backend(self):
        if self._backend is None:
            self._backend=_LocalBoltBackend(self.checkpoint_path)
        return self._backend

    def predict(self,state: None,context: InferenceContext)->PredictionBatch:
        if state is not None:
            raise ValueError("Inference-only foundation model accepts no fitted state")
        request=context.task.request
        if ((request.target,context.task.output_kind,request.calendar,request.horizon_unit)!=
                ("finthesis/log-return","point","utc_daily","utc_day")
                or type(request.horizon) is not int or not 1<=request.horizon<=64):
            raise ValueError("Only point log-return with 1–64 UTC daily horizon supported")
        if context.origin_at<MODEL_PUBLICATION:
            raise ValueError("Forecast origin predates pinned model availability")
        if not context.target_ends:
            raise ValueError("Explicit target ends required")
        histories={}
        for asset,end in sorted(context.target_ends.items()):
            rows=sorted((row for row in context.features.rows if row.asset==asset),key=lambda row:row.observed_at)
            if len(rows)<self.context_length or len({row.observed_at for row in rows})!=len(rows):
                raise ValueError("Missing or duplicate price history")
            rows=rows[-self.context_length:]
            last=rows[-1].observed_at
            if (any(row.observed_at!=row.observed_at.replace(hour=0,minute=0,second=0,microsecond=0) for row in rows)
                    or any(right.observed_at-left.observed_at!=timedelta(days=1) for left,right in zip(rows,rows[1:]))
                    or not last<=context.origin_at<last+timedelta(days=1)
                    or end!=last+timedelta(days=request.horizon)):
                raise ValueError("Daily price history or target horizon does not align")
            closes=tuple(finite_number(row.values.get("close"),"close") for row in rows)
            if any(value<=0 or value>3.4e38 or value<1.2e-38 for value in closes):
                raise ValueError("Close prices must be positive finite float32 normal values")
            histories[asset]=closes
        backend=self._load_backend()
        result=[]
        for asset,closes in histories.items():
            forecast=tuple(finite_number(value,"median price") for value in backend.predict_median(closes,request.horizon))
            if len(forecast)!=request.horizon or any(value<=0 for value in forecast):
                raise ValueError("Model returned invalid positive price trajectory")
            value=log(forecast[-1])-log(closes[-1])
            result.append(Prediction(asset,context.origin_at,context.target_ends[asset],value=value))
        return PredictionBatch(tuple(result))

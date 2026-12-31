"""Optional CPU-only Chronos-2-Synth adapter, pinned and offline.

Official sources: https://huggingface.co/autogluon/chronos-2-synth/tree/3607918a9fd027d5c465d8213e46b98e2c041cea
and https://github.com/amazon-science/chronos-forecasting/releases/tag/v2.3.2
declare Apache-2.0 for model and library. The existing project pin includes
config/weights digests below. Install the separate requirements-chronos2.txt
environment (CPU torch from https://download.pytorch.org/whl/cpu). No automatic
download, hosted inference, GPU, pickle, or full-finetune fallback.
"""

from base64 import b64decode, b64encode
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from hashlib import file_digest, sha256
from importlib.metadata import version
from math import isfinite, log
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic
from typing import ClassVar, Mapping, Protocol

from ...core.contracts import (
    ComponentManifest, InferenceContext, Prediction, PredictionBatch, TaskDefinition, TrainingContext,
)

MODEL_ID = "autogluon/chronos-2-synth"
REVISION = "3607918a9fd027d5c465d8213e46b98e2c041cea"
WEIGHTS_SHA256 = "920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e"
CONFIG_SHA256 = "01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37"
QUANTILES = (.1, .5, .9)
DAY = timedelta(days=1)
MAX_ADAPTER_BYTES = 16 * 1024 * 1024
TASKS = {"finthesis/log-return": "point", "finthesis/log-return-quantiles": "quantile"}
DEPENDENCIES = ("chronos-forecasting==2.3.2", "torch==2.6.0", "transformers==4.57.6",
                "safetensors==0.6.2", "peft==0.18.1")


def _finite(value: object) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Expected finite numeric Chronos input/output")
    return float(value)


def _task(task: TaskDefinition) -> int:
    req = task.request
    if (TASKS.get(req.target) != task.output_kind or req.horizon_unit != "utc_day"
            or req.calendar != "utc_daily" or type(req.horizon) is not int or not 1 <= req.horizon <= 7):
        raise ValueError("Chronos supports UTC daily log-price return (point or quantile), horizon 1–7")
    return req.horizon


@contextmanager
def _offline_hub():
    """PEFT v0.18.1 checks this environment flag before Hub metadata lookup."""
    prior = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prior


def _lora_config() -> dict:
    return {"r": 4, "lora_alpha": 8, "target_modules": ["self_attention.q", "self_attention.v"], "lora_dropout": 0.0}


@dataclass(frozen=True)
class FineTuneConfig:
    context_length: int = 32
    steps: int = 4
    batch_size: int = 1
    learning_rate: float = 1e-5
    seed: int = 42
    max_seconds: int = 120

    def __post_init__(self) -> None:
        for name, lower, upper in (("context_length", 16, 128), ("steps", 1, 64), ("batch_size", 1, 4),
                                   ("seed", 0, 2**32-1), ("max_seconds", 1, 600)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"Invalid bounded CPU {name}")
        if not 0 < _finite(self.learning_rate) <= .001:
            raise ValueError("Invalid LoRA learning rate")


@dataclass(frozen=True)
class AdapterWeights:
    """Bounded, hashed adapter-only bytes; a fixture format never loads as real."""

    format: str
    data: str = field(repr=False)
    sha256: str

    @classmethod
    def from_bytes(cls, format: str, value: bytes) -> "AdapterWeights":
        if not isinstance(value, bytes) or not 0 < len(value) <= MAX_ADAPTER_BYTES:
            raise ValueError("Adapter checkpoint exceeds safe byte bounds")
        return cls(format, b64encode(value).decode("ascii"), sha256(value).hexdigest())

    def __post_init__(self) -> None:
        self.to_bytes()

    def to_bytes(self) -> bytes:
        if self.format not in ("safetensors", "fixture-mock") or not isinstance(self.data, str):
            raise ValueError("Unsupported adapter checkpoint format")
        if len(self.data) > ((MAX_ADAPTER_BYTES + 2) // 3) * 4:
            raise ValueError("Adapter checkpoint exceeds safe byte bounds")
        try:
            data = b64decode(self.data, validate=True)
        except (ValueError, TypeError) as error:
            raise ValueError("Invalid encoded adapter checkpoint") from error
        if not 0 < len(data) <= MAX_ADAPTER_BYTES or sha256(data).hexdigest() != self.sha256:
            raise ValueError("Adapter checkpoint checksum mismatch")
        return data


class ChronosBackend(Protocol):
    format: str

    def quantiles(self, history: tuple[float, ...], horizon: int,
                  context_length: int, adapter: AdapterWeights | None = None
                  ) -> tuple[tuple[float, ...], ...]: ...

    def fine_tune(self, histories: tuple[tuple[float, ...], ...], horizon: int,
                  config: FineTuneConfig) -> AdapterWeights: ...


class LocalCPUBackend:
    """Lazy reviewed pinned backend. No optional import until actual model use."""

    format = "safetensors"

    def __init__(self, checkpoint_path: str) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._pipeline = None
        self._tuned = None
        self._adapter_digest = None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from chronos import Chronos2Pipeline
        except ImportError as error:
            raise RuntimeError("Install the separate pinned requirements-chronos2.txt CPU environment") from error
        for dependency, pinned in (("torch", "2.6.0"), ("chronos-forecasting", "2.3.2"),
                                   ("transformers", "4.57.6"), ("safetensors", "0.6.2")):
            if version(dependency).split("+")[0] != pinned:
                raise RuntimeError(f"Expected pinned {dependency}=={pinned}")
        if torch.version.cuda is not None:
            raise RuntimeError("This adapter requires the CPU-only PyTorch build")
        # Copy only the two reviewed files, then hash the exact isolated bytes
        # loaded. No repository config, arbitrary code, or model downloads.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for filename, expected in (("config.json", CONFIG_SHA256), ("model.safetensors", WEIGHTS_SHA256)):
                source = self.checkpoint_path / filename
                if not source.is_file() or source.is_symlink():
                    raise RuntimeError("Explicit local pinned config and safetensors files required")
                copyfile(source, root / filename)
                with (root / filename).open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError("Chronos pinned checkpoint checksum mismatch")
            self._pipeline = Chronos2Pipeline.from_pretrained(
                str(root), device_map="cpu", torch_dtype=torch.float32,
                local_files_only=True, use_safetensors=True, trust_remote_code=False, token=False,
            )
        self.torch = torch
        return self._pipeline

    def _restore(self, adapter: AdapterWeights):
        if adapter.format != self.format:
            raise ValueError("Fixture mock checkpoint cannot enter actual CPU backend")
        if self._adapter_digest == adapter.sha256:
            return self._tuned
        base = self._load()
        try:
            from copy import deepcopy
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
            from safetensors.torch import load
            from chronos import Chronos2Pipeline
        except ImportError as error:
            raise RuntimeError("Install pinned PEFT/safetensors") from error
        if version("peft") != "0.18.1":
            raise RuntimeError("Expected pinned PEFT 0.18.1")
        model = get_peft_model(deepcopy(base.model), LoraConfig(**_lora_config()))
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        weights = load(adapter.to_bytes())
        if set(weights) != set(expected):
            raise ValueError("Unexpected LoRA tensor keys")
        for key, tensor in weights.items():
            if (tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype
                    or not self.torch.isfinite(tensor).all().item()):
                raise ValueError("Invalid LoRA tensor shape, dtype or values")
        result = set_peft_model_state_dict(model, weights)
        if result.unexpected_keys:
            raise ValueError("Unexpected adapter load keys")
        restored = get_peft_model_state_dict(model, save_embedding_layers=False)
        if set(restored) != set(weights) or any(not self.torch.equal(restored[key], weights[key]) for key in weights):
            raise ValueError("Adapter restore did not round-trip exact weights")
        model.eval()
        self._tuned = Chronos2Pipeline(model=model)
        self._adapter_digest = adapter.sha256
        return self._tuned

    def quantiles(self, history, horizon, context_length, adapter=None):
        pipeline = self._load() if adapter is None else self._restore(adapter)
        previous = self.torch.get_num_threads()
        self.torch.set_num_threads(1)
        try:
            with self.torch.inference_mode():
                values, _ = pipeline.predict_quantiles(
                    [self.torch.as_tensor(history, dtype=self.torch.float32)],
                    prediction_length=horizon, quantile_levels=list(QUANTILES),
                    context_length=context_length, cross_learning=False, batch_size=1,
                )
            if len(values) != 1 or tuple(values[0].shape) != (1, horizon, len(QUANTILES)):
                raise ValueError("Invalid Chronos univariate quantile tensor shape")
            return tuple(tuple(float(v) for v in row) for row in values[0][0].detach().cpu().tolist())
        finally:
            self.torch.set_num_threads(previous)

    def fine_tune(self, histories, horizon, config):
        pipeline = self._load()
        try:
            import peft
            import numpy as np
            import random
            from transformers import TrainerCallback
            from safetensors.torch import save
            from transformers.utils import is_peft_available
        except ImportError as error:
            raise RuntimeError("Pinned PEFT required; no full-finetuning fallback") from error
        if version("peft") != "0.18.1" or not is_peft_available():
            raise RuntimeError("Pinned PEFT required; no full-finetuning fallback")
        torch = self.torch
        started = monotonic()
        verified = []

        class Guard(TrainerCallback):
            def on_train_begin(self, args, state, control, model=None, **kwargs):
                if model is None or not hasattr(model, "get_nb_trainable_parameters"):
                    raise RuntimeError("Expected PEFT LoRA, refusing full fine-tune")
                trainable, total = model.get_nb_trainable_parameters()
                if not 0 < trainable < total:
                    raise RuntimeError("Invalid LoRA trainable parameter count")
                verified.append((trainable, total))
                self.on_step_end(args, state, control)

            def on_step_end(self, args, state, control, **kwargs):
                if monotonic() - started > config.max_seconds:
                    raise TimeoutError("CPU fine-tune exceeded cooperative step budget")

        previous_threads = torch.get_num_threads()
        previous_determinism = torch.are_deterministic_algorithms_enabled()
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            with _offline_hub(), torch.random.fork_rng(devices=[]), TemporaryDirectory() as output:
                random.seed(config.seed)
                np.random.seed(config.seed)
                torch.manual_seed(config.seed)
                tuned = pipeline.fit(
                    inputs=[{"target": torch.as_tensor(history, dtype=torch.float32)} for history in histories],
                    prediction_length=horizon, validation_inputs=None, finetune_mode="lora",
                    lora_config=_lora_config(), context_length=config.context_length,
                    min_past=config.context_length, learning_rate=config.learning_rate,
                    num_steps=config.steps, batch_size=config.batch_size,
                    output_dir=Path(output), callbacks=[Guard()], remove_printer_callback=True,
                    seed=config.seed, data_seed=config.seed, full_determinism=True,
                    optim="adamw_torch", logging_steps=1, disable_tqdm=True, report_to="none",
                    save_strategy="no", save_safetensors=True,
                )
                if not verified or monotonic() - started > config.max_seconds:
                    raise TimeoutError("LoRA training did not complete within verified CPU budget")
                state = peft.get_peft_model_state_dict(tuned.model, save_embedding_layers=False)
                tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in state.items()}
                if not tensors or not all(torch.isfinite(tensor).all().item() for tensor in tensors.values()):
                    raise ValueError("Invalid fitted LoRA adapter tensors")
                return AdapterWeights.from_bytes(self.format, save(tensors))
        finally:
            torch.set_num_threads(previous_threads)
            torch.use_deterministic_algorithms(previous_determinism)
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def _history(context: InferenceContext, asset: str, horizon: int, length: int, price_field: str) -> tuple[float, ...]:
    rows = sorted((row for row in context.features.rows if row.asset == asset),
                  key=lambda row: row.observed_at)
    if len(rows) < length + horizon:
        raise ValueError("Insufficient point-in-time Chronos sequence history")
    rows = rows[-(length+horizon):]
    if (any(a.observed_at + DAY != b.observed_at for a, b in zip(rows, rows[1:]))
            or any(row.observed_at != row.observed_at.replace(hour=0, minute=0, second=0, microsecond=0)
                   for row in rows)):
        raise ValueError("Chronos requires contiguous UTC close observations")
    if context.target_ends[asset] != rows[-1].observed_at + horizon * DAY:
        raise ValueError("Chronos current close does not match requested horizon")
    prices = [_finite(row.values.get(price_field)) for row in rows]
    if any(price <= 0 for price in prices):
        raise ValueError("Chronos log-price input requires positive prices")
    return tuple(log(prices[i])-log(prices[i-horizon]) for i in range(horizon, len(prices)))


@dataclass(frozen=True)
class Chronos2ZeroShot:
    checkpoint_path: str
    context_length: int = 32
    price_field: str = "close"
    backend: ChronosBackend | None = field(default=None, repr=False, compare=False)
    manifest: ClassVar[ComponentManifest] = ComponentManifest(
        "finthesis/chronos2-zero-shot", "model", "0.1.0",
        "Pinned local Chronos-2-Synth zero-shot returns", "MIT",
        ("point", "quantile", "inference-only", "sequence-context"), DEPENDENCIES)

    def __post_init__(self):
        if not isinstance(self.checkpoint_path, str) or not self.checkpoint_path.strip():
            raise ValueError("Explicit local checkpoint path required")
        if type(self.context_length) is not int or not 16 <= self.context_length <= 128:
            raise ValueError("Context length must be 16–128 rolling observations")
        if not isinstance(self.price_field, str) or not self.price_field.strip():
            raise ValueError("Explicit positive price field required")

    def _backend(self):
        if self.backend is None:
            object.__setattr__(self, "backend", LocalCPUBackend(self.checkpoint_path))
        return self.backend

    def _predict(self, context, adapter):
        horizon = _task(context.task)
        if not context.target_ends:
            raise ValueError("Explicit forecast target required")
        backend = self._backend()
        if adapter is not None and adapter.format != backend.format:
            raise ValueError("Checkpoint backend format differs from trusted backend")
        predictions = []
        for asset, end in sorted(context.target_ends.items()):
            history = _history(context, asset, horizon, self.context_length, self.price_field)
            path = backend.quantiles(history, horizon, self.context_length, adapter)
            if len(path) != horizon or any(len(row) != len(QUANTILES) for row in path):
                raise ValueError("Unexpected Chronos quantile shape")
            values = tuple(tuple(_finite(v) for v in row) for row in path)
            if any(any(a > b for a, b in zip(row, row[1:])) for row in values):
                raise ValueError("Crossing Chronos quantiles")
            # Terminal h-step rolling h-day log return, not a sum of marginals.
            last = values[-1]
            predictions.append(Prediction(asset, context.origin_at, end,
                                          value=last[1] if context.task.output_kind == "point" else None,
                                          quantiles=dict(zip(QUANTILES, last)) if context.task.output_kind == "quantile" else {}))
        return PredictionBatch(tuple(predictions))

    def predict(self, state: None, context: InferenceContext) -> PredictionBatch:
        if state is not None:
            raise ValueError("Zero-shot Chronos requires no fitted state")
        return self._predict(context, None)


@dataclass(frozen=True)
class ChronosLoRAState:
    task: TaskDefinition
    cutoff: datetime
    adapter: AdapterWeights


@dataclass(frozen=True)
class Chronos2LoRA(Chronos2ZeroShot):
    steps: int = 4
    batch_size: int = 1
    learning_rate: float = 1e-5
    seed: int = 42
    max_seconds: int = 120
    manifest: ClassVar[ComponentManifest] = ComponentManifest(
        "finthesis/chronos2-lora", "model", "0.1.0",
        "Pinned local Chronos-2-Synth train-only CPU LoRA", "MIT",
        ("point", "quantile", "trainable", "sequence-context"), DEPENDENCIES)

    def __post_init__(self):
        super().__post_init__()
        self.config()

    def config(self):
        return FineTuneConfig(self.context_length, self.steps, self.batch_size, self.learning_rate,
                              self.seed, self.max_seconds)

    def fit(self, context: TrainingContext) -> ChronosLoRAState:
        horizon = _task(context.task)
        # Only the settled/purged training labels carry target values. No raw
        # full-history input, held-out labels, or validation dataset is accepted.
        by_asset = {}
        for label in context.labels:
            target = label.target_end
            if (target != target.replace(hour=0, minute=0, second=0, microsecond=0)
                    or not target-horizon*DAY <= label.origin_at < target-(horizon-1)*DAY
                    or label.settled_at > context.cutoff or target >= context.cutoff):
                raise ValueError("Invalid settled training horizon/cutoff")
            by_asset.setdefault(label.asset, []).append((target, _finite(label.value)))
        histories = []
        for asset in sorted(by_asset):
            ordered = sorted(by_asset[asset])
            if len(ordered) < self.context_length+horizon or any(a[0]+DAY != b[0] for a,b in zip(ordered,ordered[1:])):
                raise ValueError("Insufficient contiguous settled training return sequence")
            histories.append(tuple(value for _, value in ordered))
        if not histories:
            raise ValueError("No settled training sequence")
        backend = self._backend()
        weights = backend.fine_tune(tuple(histories), horizon, self.config())
        if not isinstance(weights, AdapterWeights) or weights.format != backend.format:
            raise ValueError("Backend returned incompatible safe adapter weights")
        return ChronosLoRAState(context.task, context.cutoff, weights)

    def predict(self, state: ChronosLoRAState, context: InferenceContext) -> PredictionBatch:
        if not isinstance(state, ChronosLoRAState) or state.task != context.task or state.cutoff > context.origin_at:
            raise ValueError("Invalid or future-fitted Chronos LoRA state")
        return self._predict(context, state.adapter)


class Chronos2LoRACodec:
    """Structural checkpoint codec: adapter bytes only, fixed reviewed config."""
    id, version = "finthesis/chronos2-lora-safetensors", 1
    model_id, model_version = Chronos2LoRA.manifest.id, Chronos2LoRA.manifest.version

    def encode(self, state, task, cutoff):
        if not isinstance(state, ChronosLoRAState) or state.task != task or state.cutoff != cutoff:
            raise ValueError("Chronos checkpoint task/cutoff mismatch")
        return {"base_revision": REVISION, "format": state.adapter.format,
                "data": state.adapter.data, "sha256": state.adapter.sha256}

    def decode(self, payload: Mapping, task, cutoff):
        if set(payload) != {"base_revision", "format", "data", "sha256"} or payload["base_revision"] != REVISION:
            raise ValueError("Unexpected Chronos base revision or codec fields")
        _task(task)
        return ChronosLoRAState(task, cutoff, AdapterWeights(payload["format"], payload["data"], payload["sha256"]))

"""Synchronous local execution of explicitly reviewed stage handlers.

The executor persists lifecycle and artifact identities, not arbitrary Python
payloads. Immutable resolved inputs and code identity (including handlers)
must be supplied by a trusted caller; handlers must not mutate input payloads; content-byte verification and durable artifact payloads belong to the
artifact store. No entry-point imports, network calls, or external spending
are performed by this module. Time/cost limits and cancellation are
cooperative; arbitrary handlers are NOT a resource or security sandbox.

A run ID binds the exact plan, code SHA and resolved input SHA identities.
Duplicate submission never retries; explicit retry appends an attempt to the
same record and consumes its remaining cumulative time/cost budget (including
per-arm limits). A new declared budget requires a new plan/run identity. An exclusive local claim prevents concurrent execution. A claim
left by process death is deliberately not reclaimed automatically.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from math import isfinite
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from types import MappingProxyType
from typing import Callable, Literal, Mapping

from ...core.registry import Registry
from ...core.research_spec import BenchmarkPlan, Budget, HypothesisPlan
from ...core.validation import ValidationPolicy
from .planner import ArtifactKind, ExecutionPlan, Stage, StageKind

RunStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
_TERMINAL = frozenset(("succeeded", "failed", "cancelled"))
_KINDS = frozenset(ArtifactKind.__args__)


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _elapsed(value: object) -> bool:
    try:
        return type(value) in (int, float) and isfinite(value) and value >= 0
    except OverflowError:
        return False


def _timestamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return datetime.fromisoformat(value).utcoffset() is not None
    except ValueError:
        return False


class ExecutionError(ValueError):
    """Invalid execution request or local lifecycle operation."""


class RunBusy(ExecutionError):
    """Run claim is active; never automatically steal it."""


class Cancelled(ExecutionError):
    pass


class TimedOut(ExecutionError):
    pass


class BudgetExceeded(ExecutionError):
    pass


class _StageError(ExecutionError):
    """Safe, executor-authored stage contract error."""


@dataclass(frozen=True)
class ArtifactValue:
    """Trusted artifact handle; this layer does not hash an arbitrary object."""

    kind: ArtifactKind
    digest: str
    value: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in _KINDS or not _digest(self.digest):
            raise ExecutionError("Artifact requires a known kind and lowercase SHA-256")


@dataclass(frozen=True)
class OutputRef:
    port: str
    kind: ArtifactKind
    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.port, str) or not self.port.strip() or self.kind not in _KINDS or not _digest(self.digest):
            raise ExecutionError("Invalid recorded output reference")


@dataclass(frozen=True)
class Failure:
    code: str
    error_type: str
    message: str


@dataclass(frozen=True)
class Transition:
    status: RunStatus
    at: str

    def __post_init__(self) -> None:
        if self.status not in ("queued", "running", "succeeded", "failed", "cancelled") or not _timestamp(self.at):
            raise ExecutionError("Invalid persisted transition")


@dataclass(frozen=True)
class StageRecord:
    stage_id: str
    status: RunStatus
    started_at: str
    ended_at: str | None = None
    outputs: tuple[OutputRef, ...] = ()
    failure: Failure | None = None
    elapsed_seconds: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        if (not isinstance(self.stage_id, str) or not self.stage_id.strip()
                or not _timestamp(self.started_at) or not _elapsed(self.elapsed_seconds)
                or self.status not in ("running", "succeeded", "failed", "cancelled")):
            raise ExecutionError("Invalid persisted stage state")
        if self.status == "running":
            if self.ended_at is not None or self.outputs or self.failure is not None:
                raise ExecutionError("Running stage cannot have terminal evidence")
        elif not _timestamp(self.ended_at):
            raise ExecutionError("Terminal stage requires an end timestamp")
        if self.status == "succeeded" and (not self.outputs or self.failure is not None):
            raise ExecutionError("Succeeded stage requires outputs and no failure")
        if self.status in ("failed", "cancelled") and (self.outputs or self.failure is None):
            raise ExecutionError("Unsuccessful stage requires failure and no outputs")
        if len({ref.port for ref in self.outputs}) != len(self.outputs):
            raise ExecutionError("Duplicate persisted output ports")


@dataclass(frozen=True)
class ScopeUsage:
    scope: str
    charged_cents: int
    elapsed_seconds: float

    def __post_init__(self) -> None:
        if (not isinstance(self.scope, str) or not self.scope.strip()
                or type(self.charged_cents) is not int or self.charged_cents < 0
                or not _elapsed(self.elapsed_seconds)):
            raise ExecutionError("Invalid persisted scope resource usage")


@dataclass(frozen=True)
class AttemptRecord:
    number: int
    transitions: tuple[Transition, ...]
    stages: tuple[StageRecord, ...] = ()
    charged_cents: int = 0
    elapsed_seconds: float = 0.0
    failure: Failure | None = None
    scope_usage: tuple[ScopeUsage, ...] = ()

    def __post_init__(self) -> None:
        for name in ("transitions", "stages", "scope_usage"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        transitions = tuple(item.status for item in self.transitions)
        if (type(self.number) is not int or self.number < 1 or not transitions
                or transitions not in (("queued",), ("queued","running"),
                    ("queued","failed"), ("queued","cancelled"),
                    ("queued","running","succeeded"), ("queued","running","failed"),
                    ("queued","running","cancelled"))):
            raise ExecutionError("Invalid persisted lifecycle transition sequence")
        if type(self.charged_cents) is not int or self.charged_cents < 0 or not _elapsed(self.elapsed_seconds):
            raise ExecutionError("Invalid persisted resource usage")
        if len({scope.scope for scope in self.scope_usage}) != len(self.scope_usage):
            raise ExecutionError("Duplicate persisted scope usage")

    @property
    def status(self) -> RunStatus:
        return self.transitions[-1].status


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    plan_sha256: str
    code_sha256: str
    input_digests: tuple[tuple[str, str], ...]
    attempts: tuple[AttemptRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_digests", tuple(tuple(pair) for pair in self.input_digests))
        object.__setattr__(self, "attempts", tuple(self.attempts))
        if not all(_digest(value) for value in (self.run_id, self.plan_sha256, self.code_sha256)):
            raise ExecutionError("Invalid persisted execution identity")
        keys = [key for key, _ in self.input_digests]
        if (keys != sorted(set(keys)) or any(not _digest(value) for _, value in self.input_digests)
                or tuple(a.number for a in self.attempts) != tuple(range(1, len(self.attempts)+1))
                or any(a.status not in ("failed","cancelled") for a in self.attempts[:-1])):
            raise ExecutionError("Invalid persisted input identities or attempt history")

        for attempt in self.attempts:
            stages = attempt.stages
            states = tuple(stage.status for stage in stages)
            if (len({stage.stage_id for stage in stages}) != len(stages)
                    or any(state != "succeeded" for state in states[:-1])
                    or (attempt.status == "queued" and stages)
                    or (attempt.status == "succeeded" and (not stages or any(state != "succeeded" for state in states)))
                    or (attempt.status in _TERMINAL and "running" in states)
                    or (attempt.status in ("failed", "cancelled")) != (attempt.failure is not None)
                    or (states and states[-1] in ("failed", "cancelled") and attempt.status not in (states[-1], "running"))):
                raise ExecutionError("Persisted stage lifecycle conflicts with attempt")
            if (sum(usage.charged_cents for usage in attempt.scope_usage) != attempt.charged_cents
                    or sum(usage.elapsed_seconds for usage in attempt.scope_usage) > attempt.elapsed_seconds + 1e-9
                    or sum(stage.elapsed_seconds for stage in stages) > attempt.elapsed_seconds + 1e-9
                    or not {stage.stage_id.rsplit(".", 1)[0] for stage in stages} <=
                           {usage.scope for usage in attempt.scope_usage}):
                raise ExecutionError("Persisted scope or stage usage conflicts with attempt totals")

    @property
    def total_charged_cents(self) -> int:
        return sum(attempt.charged_cents for attempt in self.attempts)

    @property
    def total_elapsed_seconds(self) -> float:
        return sum(attempt.elapsed_seconds for attempt in self.attempts)

    @property
    def latest_attempt(self) -> AttemptRecord:
        return self.attempts[-1]

    @property
    def status(self) -> RunStatus:
        return self.latest_attempt.status

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "RunRecord":
        def failure(value):
            return Failure(**value) if value is not None else None

        attempts = []
        for raw in data["attempts"]:
            stages = []
            for stage in raw["stages"]:
                values = dict(stage)
                values["outputs"] = tuple(OutputRef(**ref) for ref in stage["outputs"])
                values["failure"] = failure(stage["failure"])
                stages.append(StageRecord(**values))
            values = dict(raw)
            values["stages"] = tuple(stages)
            values["transitions"] = tuple(Transition(**item) for item in raw["transitions"])
            values["failure"] = failure(raw["failure"])
            # Initial unreleased versions had no scope accounting. Do not
            # accept nonzero usage without per-scope evidence.
            values["scope_usage"] = tuple(ScopeUsage(**item) for item in raw["scope_usage"])
            attempts.append(AttemptRecord(**values))
        return cls(data["run_id"], data["plan_sha256"], data["code_sha256"],
                   tuple(tuple(pair) for pair in data["input_digests"]), tuple(attempts))


@dataclass(frozen=True)
class ExecutionResult:
    record: RunRecord
    outputs: Mapping[tuple[str, str], ArtifactValue] = field(default_factory=dict, repr=False)
    reused: bool = False
    error: Exception | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))


class LocalRunStore:
    """Atomic local JSON records and attempt-scoped cancellation markers."""

    def __init__(self, root: str | Path, *, read_only: bool=False) -> None:
        self.root = Path(root)
        if type(read_only) is not bool:
            raise ExecutionError("Explicit read-only mode must be boolean")
        self.read_only=read_only
        if read_only:
            if self.root.is_symlink() or not self.root.is_dir():
                raise ExecutionError("Read-only run store requires an existing trusted directory")
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self._sync_directory(self.root.parent)

    def _writable(self) -> None:
        if self.read_only:
            raise ExecutionError("Run store is read-only")

    def _directory(self, run_id: str) -> Path:
        if not _digest(run_id):
            raise ExecutionError("Run ID must be lowercase SHA-256")
        return self.root / run_id

    def read(self, run_id: str) -> RunRecord | None:
        path = self._directory(run_id) / "run.json"
        if self.read_only and (path.parent.is_symlink() or path.is_symlink() or (path.exists() and not path.is_file())):
            raise ExecutionError("Unsafe read-only run evidence path")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExecutionError("Invalid persisted run JSON") from error
        try:
            result = RunRecord.from_dict(payload)
        except (KeyError, TypeError, ValueError) as error:
            raise ExecutionError("Invalid persisted run record") from error
        if result.run_id != run_id or not result.attempts:
            raise ExecutionError("Run record identity or history is invalid")
        return result

    @staticmethod
    def _sync_directory(directory: Path) -> None:
        if hasattr(os, "O_DIRECTORY"):
            descriptor = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def save(self, record: RunRecord) -> None:
        self._writable()
        directory = self._directory(record.run_id)
        directory.mkdir(exist_ok=True)
        self._sync_directory(self.root)
        path = directory / "run.json"
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                    prefix=".record-", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(record.to_dict(), stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            # Persist the directory entry where the platform supports it.
            self._sync_directory(directory)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @contextmanager
    def claim(self, run_id: str):
        self._writable()
        directory = self._directory(run_id)
        directory.mkdir(exist_ok=True)
        self._sync_directory(self.root)
        path = directory / ".claim"
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            raise RunBusy("Run has an active or abandoned local claim") from error
        os.close(descriptor)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    def request_cancel(self, run_id: str, attempt: int) -> None:
        self._writable()
        if type(attempt) is not int or attempt < 1:
            raise ExecutionError("Invalid attempt number")
        directory = self._directory(run_id)
        path = directory / f"cancel-{attempt}"
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self._sync_directory(directory)

    def cancellation_requested(self, run_id: str, attempt: int) -> bool:
        return (self._directory(run_id) / f"cancel-{attempt}").exists()


def _scope_budget(plan: ExecutionPlan, scope: str) -> Budget:
    spec = plan.spec
    group = spec.plan.benchmark if isinstance(spec.plan, HypothesisPlan) else spec.plan
    if isinstance(group, BenchmarkPlan) and scope.startswith("arm-"):
        return group.experiments[int(scope.split("-")[1])].budget
    return spec.budget


class _Tracker:
    def __init__(self, plan: ExecutionPlan, history: tuple[AttemptRecord, ...],
                 clock: Callable[[], float], cancelled: Callable[[], bool]):
        self.plan, self.clock, self.cancelled = plan, clock, cancelled
        self.start = clock()
        self.prior_elapsed = sum(attempt.elapsed_seconds for attempt in history)
        self.prior_charged = sum(attempt.charged_cents for attempt in history)
        self.prior_scope_elapsed: dict[str, float] = {}
        self.prior_scope_charges: dict[str, int] = {}
        for attempt in history:
            for usage in attempt.scope_usage:
                self.prior_scope_elapsed[usage.scope] = self.prior_scope_elapsed.get(usage.scope, 0.0) + usage.elapsed_seconds
                self.prior_scope_charges[usage.scope] = self.prior_scope_charges.get(usage.scope, 0) + usage.charged_cents
        self.scope_elapsed: dict[str, float] = {}
        self.scope_charges: dict[str, int] = {}
        self.active_scope: str | None = None
        self.active_started = self.start
        self.charged_cents = 0
        self.persist: Callable[[], None] = lambda: None

    def _duration(self, start: float, now: float) -> float:
        elapsed = now - start
        if not _elapsed(elapsed):
            raise ExecutionError("Invalid monotonic elapsed time")
        return float(elapsed)

    def _activate(self, scope: str, now: float) -> None:
        if scope == self.active_scope:
            return
        if self.active_scope is not None:
            self.scope_elapsed[self.active_scope] = self.scope_elapsed.get(self.active_scope, 0.0) + self._duration(self.active_started, now)
        self.active_scope = scope
        self.active_started = now

    def snapshot(self) -> tuple[float, tuple[ScopeUsage, ...]]:
        now = self.clock()
        elapsed = self._duration(self.start, now)
        scopes = dict(self.scope_elapsed)
        if self.active_scope is not None:
            scopes[self.active_scope] = scopes.get(self.active_scope, 0.0) + self._duration(self.active_started, now)
        return elapsed, tuple(ScopeUsage(scope, self.scope_charges.get(scope, 0), scopes.get(scope, 0.0))
                              for scope in sorted(scopes.keys() | self.scope_charges.keys()))

    def check(self, scope: str | None = None) -> None:
        if self.cancelled():
            raise Cancelled("Cancellation requested")
        now = self.clock()
        if self.prior_elapsed + self._duration(self.start, now) >= self.plan.spec.budget.max_seconds:
            raise TimedOut("Cumulative run time budget exhausted")
        # Check the active scope before switching or finishing; persistence
        # overhead between stages also consumes its declared wall-time budget.
        if self.active_scope is not None:
            active = self.active_scope
            elapsed = self.scope_elapsed.get(active, 0.0) + self._duration(self.active_started, now)
            if self.prior_scope_elapsed.get(active, 0.0) + elapsed >= _scope_budget(self.plan, active).max_seconds:
                raise TimedOut("Cumulative stage scope time budget exhausted")
        if scope is not None:
            self._activate(scope, now)
            elapsed = self.scope_elapsed.get(scope, 0.0) + self._duration(self.active_started, now)
            if self.prior_scope_elapsed.get(scope, 0.0) + elapsed >= _scope_budget(self.plan, scope).max_seconds:
                raise TimedOut("Cumulative stage scope time budget exhausted")

    def charge(self, scope: str, cents: int) -> None:
        if type(cents) is not int or cents < 0:
            raise ExecutionError("Charge must be a nonnegative integer number of cents")
        self.check(scope)
        scoped = self.scope_charges.get(scope, 0) + cents
        if (self.prior_scope_charges.get(scope, 0) + scoped > _scope_budget(self.plan, scope).max_cost_cents
                or self.prior_charged + self.charged_cents + cents > self.plan.spec.budget.max_cost_cents):
            raise BudgetExceeded("Cumulative declared cost budget exhausted")
        self.charged_cents += cents
        self.scope_charges[scope] = scoped
        self.persist()


@dataclass(frozen=True)
class StageContext:
    """Cooperative budget/cancel interface and one stage's trusted dataset binding."""

    plan: ExecutionPlan
    stage: Stage
    run_id: str
    attempt: int
    code_sha256: str
    dataset_binding_digest: str | None
    resolved_dataset: ArtifactValue | None
    _tracker: _Tracker = field(repr=False, compare=False)
    network_authorized: bool = False

    def check(self) -> None:
        self._tracker.check(self.stage.scope)

    def charge(self, cents: int) -> None:
        """Reserve declared cents before handler work; not payment authorization."""
        self._tracker.charge(self.stage.scope, cents)


StageHandler = Callable[[Stage, Mapping[str, ArtifactValue], StageContext], Mapping[str, ArtifactValue]]


def _failure(error: Exception) -> Failure:
    code = ("cancelled" if isinstance(error, Cancelled) else
            "timeout" if isinstance(error, TimedOut) else
            "budget_exceeded" if isinstance(error, BudgetExceeded) else
            "execution_error")
    # Arbitrary handler exception messages can contain credentials, paths or
    # payloads. Persist only a safe message and the exception type; the original
    # exception is available to the trusted caller on the in-memory result.
    if isinstance(error, Cancelled):
        message = "Cancellation requested"
    elif isinstance(error, TimedOut):
        message = "Declared time budget exhausted"
    elif isinstance(error, BudgetExceeded):
        message = "Declared cost budget exhausted"
    elif isinstance(error, _StageError):
        message = str(error)
    else:
        message = "Stage handler or executor failed"
    return Failure(code, type(error).__name__, message)


class LocalExecutor:
    """Single-worker synchronous executor with explicit, trusted stage dispatch."""

    def __init__(self, store: LocalRunStore, registry: Registry,
                 handlers: Mapping[StageKind, StageHandler], *, code_sha256: str,
                 policy: ValidationPolicy = ValidationPolicy(), allow_network: bool = False,
                 clock: Callable[[], float] = monotonic) -> None:
        if not isinstance(store, LocalRunStore) or not isinstance(registry, Registry):
            raise ExecutionError("Explicit local run store and trusted registry required")
        if not _digest(code_sha256):
            raise ExecutionError("Explicit trusted runtime/code SHA-256 required")
        if type(allow_network) is not bool or not callable(clock):
            raise ExecutionError("Invalid executor network policy or clock")
        if any(kind not in StageKind.__args__ or not callable(handler) for kind, handler in handlers.items()):
            raise ExecutionError("Expected trusted handlers keyed by known stage kind")
        self.store, self.registry = store, registry
        self.handlers = MappingProxyType(dict(handlers))
        self.code_sha256, self.policy, self.allow_network = code_sha256, policy, allow_network
        self.clock = clock

    def _preflight(self, plan: ExecutionPlan, resolved: Mapping[str, ArtifactValue]
                   ) -> tuple[str, tuple[tuple[str, str], ...], Mapping[str, ArtifactValue]]:
        if not isinstance(plan, ExecutionPlan):
            raise ExecutionError("Expected compiled ExecutionPlan")
        plan.verify_registry(self.registry, policy=self.policy)
        if not self.allow_network:
            for plugin in plan.plugins:
                if self.registry.lookup(plugin.id, family=plugin.kind, version=plugin.version).manifest.network_required:
                    raise ExecutionError("Runtime network permission is not granted")
        expected: dict[str, str] = {}
        for stage in plan.stages:
            if stage.kind == "bind-data":
                expected[f"dataset:{stage.id}"] = "dataset_binding"
            for binding in stage.inputs:
                if binding.digest_key is not None:
                    expected[binding.digest_key] = binding.port.kind
        if not isinstance(resolved, Mapping) or set(resolved) != set(expected):
            raise ExecutionError("Expected exact resolved artifact input keys")
        for key, kind in expected.items():
            if not isinstance(resolved[key], ArtifactValue) or resolved[key].kind != kind:
                raise ExecutionError(f"Resolved artifact kind mismatch: {key}")
        frozen = MappingProxyType(dict(resolved))
        identities = tuple(sorted((key, value.digest) for key, value in frozen.items()))
        run_id = plan.idempotency_key(dict(identities), code_sha256=self.code_sha256)
        return run_id, identities, frozen

    def _existing(self, run_id: str, plan: ExecutionPlan,
                  identities: tuple[tuple[str, str], ...]) -> RunRecord | None:
        record = self.store.read(run_id)
        if record is not None and (record.plan_sha256, record.code_sha256, record.input_digests) != (
                plan.fingerprint(), self.code_sha256, identities):
            raise ExecutionError("Existing run identity conflicts with requested execution")
        return record

    def submit(self, plan: ExecutionPlan, resolved: Mapping[str, ArtifactValue]) -> ExecutionResult:
        run_id, identities, values = self._preflight(plan, resolved)
        existing = self._existing(run_id, plan, identities)
        if existing is not None:
            return ExecutionResult(existing, reused=True)
        try:
            with self.store.claim(run_id):
                existing = self._existing(run_id, plan, identities)
                if existing is not None:
                    return ExecutionResult(existing, reused=True)
                record = RunRecord(run_id, plan.fingerprint(), self.code_sha256, identities, ())
                return self._execute(plan, values, record)
        except RunBusy:
            existing = self._existing(run_id, plan, identities)
            if existing is not None:
                return ExecutionResult(existing, reused=True)
            raise

    def retry(self, plan: ExecutionPlan, resolved: Mapping[str, ArtifactValue],
              *, after_attempt: int) -> ExecutionResult:
        """Explicit retry following one known failed/cancelled attempt, never duplicate."""
        if type(after_attempt) is not int or after_attempt < 1:
            raise ExecutionError("Positive previous attempt number required")
        run_id, identities, values = self._preflight(plan, resolved)
        existing = self._existing(run_id, plan, identities)
        if existing is None:
            raise ExecutionError("Cannot retry unknown run")
        if existing.latest_attempt.number > after_attempt:
            return ExecutionResult(existing, reused=True)
        with self.store.claim(run_id):
            existing = self._existing(run_id, plan, identities)
            if existing.latest_attempt.number > after_attempt:
                return ExecutionResult(existing, reused=True)
            if existing.latest_attempt.number != after_attempt or existing.status not in ("failed", "cancelled"):
                raise ExecutionError("Retry requires the current failed or cancelled attempt")
            return self._execute(plan, values, existing)

    def cancel(self, run_id: str, *, attempt: int | None = None) -> RunRecord:
        record = self.store.read(run_id)
        if record is None:
            raise ExecutionError("Unknown run")
        current = record.latest_attempt.number
        if attempt is not None and (type(attempt) is not int or attempt != current):
            raise ExecutionError("Cancellation attempt does not match current run")
        if record.status not in _TERMINAL:
            self.store.request_cancel(run_id, current)
        return record

    def _execute(self, plan: ExecutionPlan, resolved: Mapping[str, ArtifactValue],
                 record: RunRecord) -> ExecutionResult:
        number = len(record.attempts) + 1
        history = record.attempts
        attempt = AttemptRecord(number, (Transition("queued", _now()),))
        self.store.save(replace(record, attempts=history + (attempt,)))
        tracker = _Tracker(plan, history, self.clock, lambda: self.store.cancellation_requested(record.run_id, number))
        outputs: dict[tuple[str, str], ArtifactValue] = {}

        def persist() -> None:
            nonlocal attempt
            elapsed, scope_usage = tracker.snapshot()
            attempt = replace(attempt, charged_cents=tracker.charged_cents, elapsed_seconds=elapsed, scope_usage=scope_usage)
            self.store.save(replace(record, attempts=history + (attempt,)))

        def status(value: RunStatus, failure: Failure | None = None) -> None:
            nonlocal attempt
            attempt = replace(attempt, transitions=attempt.transitions + (Transition(value, _now()),), failure=failure)
            persist()

        tracker.persist = persist
        execution_error = None
        try:
            tracker.check()
            status("running")
            for stage in plan.stages:
                tracker.check(stage.scope)
                began = self.clock()
                started = StageRecord(stage.id, "running", _now())
                attempt = replace(attempt, stages=attempt.stages + (started,))
                persist()
                try:
                    handler = self.handlers.get(stage.kind)
                    if handler is None:
                        raise _StageError(f"No trusted handler for stage kind {stage.kind}")
                    inputs = {}
                    for binding in stage.inputs:
                        artifact = (resolved[binding.digest_key] if binding.digest_key is not None
                                    else outputs[(binding.producer, binding.output)])
                        if artifact.kind != binding.port.kind:
                            raise _StageError("Stage input kind mismatch")
                        inputs[binding.port.name] = artifact
                    scoped_dataset = resolved.get(f"dataset:{stage.scope}.bind-data")
                    dataset = scoped_dataset if stage.kind == "bind-data" else None
                    context = StageContext(plan, stage, record.run_id, number, self.code_sha256,
                                           scoped_dataset.digest if scoped_dataset else None, dataset, tracker,
                                           self.allow_network and _scope_budget(plan, stage.scope).allow_network)
                    result = handler(stage, MappingProxyType(inputs), context)
                    tracker.check(stage.scope)
                    expected = {port.name: port.kind for port in stage.outputs}
                    if not isinstance(result, Mapping) or set(result) != set(expected):
                        raise _StageError("Stage output ports differ from declared graph")
                    refs = []
                    for name, kind in expected.items():
                        artifact = result[name]
                        if not isinstance(artifact, ArtifactValue) or artifact.kind != kind:
                            raise _StageError("Stage output artifact kind mismatch")
                        if dataset is not None and artifact.digest != dataset.digest:
                            raise _StageError("Dataset binding differs from resolved input identity")
                        refs.append(OutputRef(name, kind, artifact.digest))
                    for name in expected:
                        outputs[(stage.id, name)] = result[name]
                    finished = replace(started, status="succeeded", ended_at=_now(),
                                       outputs=tuple(refs), elapsed_seconds=self.clock()-began)
                except Exception as error:
                    failure = _failure(error)
                    finished = replace(started, status="cancelled" if isinstance(error, Cancelled) else "failed",
                                       ended_at=_now(), failure=failure, elapsed_seconds=self.clock()-began)
                    attempt = replace(attempt, stages=attempt.stages[:-1] + (finished,))
                    persist()
                    raise
                attempt = replace(attempt, stages=attempt.stages[:-1] + (finished,))
                persist()
            tracker.check()
            status("succeeded")
        except Exception as error:
            execution_error = error
            status("cancelled" if isinstance(error, Cancelled) else "failed", _failure(error))
        return ExecutionResult(replace(record, attempts=history + (attempt,)), outputs, error=execution_error)

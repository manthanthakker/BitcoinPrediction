"""Read-only comparisons of verified saved research evidence.

No model, evaluator, strategy, provider or executor is called here. Metrics
are exactly the saved values; comparisons compute only counts and arithmetic
differences. Unmatched scored cohorts never receive a comparative delta.
Unknown uncertainty is explicit, not a confidence estimate. Plot data and
SVG rendering use saved observations and preserve missing-value gaps.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from html import escape
import json
from math import isfinite
from typing import Iterable

from ...core.research_spec import BacktestPlan, BenchmarkPlan, HypothesisPlan, ResearchSpec
from ..artifacts.records import (
    EquityEvidence, LabelEvidence, MetricEvidence, MetricRecord, PredictionEvidence, canonical, plain,
)
from ..artifacts.store import ArtifactStore, RunManifest


class ComparisonError(ValueError):
    """Comparison could not be constructed from saved evidence."""


class IncompatibleRuns(ComparisonError):
    """Run scopes, cohort identities, or metric definitions do not align."""


class MissingEvidence(ComparisonError):
    """A requested run scope lacks required saved evidence."""


@dataclass(frozen=True)
class RunSelection:
    run_id: str
    attempt: int | None = None
    scope: str = "root"
    label: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id,str) or len(self.run_id)!=64 or any(c not in "0123456789abcdef" for c in self.run_id):
            raise ComparisonError("Expected lowercase SHA-256 run ID")
        if self.attempt is not None and (type(self.attempt) is not int or self.attempt<1):
            raise ComparisonError("Attempt must be a positive integer")
        if not isinstance(self.scope,str) or not self.scope.strip():
            raise ComparisonError("Explicit scope required")
        if self.label is not None and (not isinstance(self.label,str) or not self.label.strip()):
            raise ComparisonError("Label must be nonempty")


@dataclass(frozen=True)
class ArmCard:
    run_id: str
    attempt: int
    scope: str
    label: str
    status: str
    failure_code: str | None
    metrics: tuple[MetricRecord,...]
    status_counts: tuple[tuple[str,int],...]


@dataclass(frozen=True)
class CohortCell:
    arm: str
    status: str
    reason: str | None
    prediction: float | None = None
    quantiles: tuple[tuple[float,float],...] = ()


@dataclass(frozen=True)
class CohortRow:
    asset: str
    origin_at: datetime
    target_end: datetime
    actual: float | None
    cells: tuple[CohortCell,...]


@dataclass(frozen=True)
class MetricDelta:
    arm: str
    metric: str
    unit: str
    direction: str
    baseline_value: float | None
    candidate_value: float | None
    baseline_samples: int | None
    candidate_samples: int | None
    delta: float | None
    improvement: float | None
    reason: str | None
    uncertainty: None = None


@dataclass(frozen=True)
class PlotPoint:
    at: datetime
    target_end: datetime | None
    value: float | None
    status: str


@dataclass(frozen=True)
class PlotSeries:
    asset: str
    label: str
    points: tuple[PlotPoint,...]


@dataclass(frozen=True)
class ComparisonReport:
    evidence_kind: str
    calendar: str
    baseline: str
    arms: tuple[ArmCard,...]
    cohort: tuple[CohortRow,...]
    deltas: tuple[MetricDelta,...]
    plot_series: tuple[PlotSeries,...]
    warnings: tuple[str,...]
    uncertainty: None = None

    def to_dict(self) -> dict[str,object]:
        return plain(self)


@dataclass(frozen=True)
class _Loaded:
    selection: RunSelection
    manifest: RunManifest
    plan: dict
    spec: ResearchSpec
    label: str
    metric: MetricEvidence | None
    prediction: PredictionEvidence | None = None
    labels: LabelEvidence | None = None
    equity: EquityEvidence | None = None


def _key(row):
    return row.asset,row.origin_at,row.target_end


def _leaf(manifest: RunManifest, scope: str) -> tuple[dict,ResearchSpec]:
    plan=json.loads(manifest.plan_json)
    root=ResearchSpec.from_dict(plan["spec"])
    if isinstance(root.plan,(BenchmarkPlan,HypothesisPlan)):
        benchmark=root.plan.benchmark if isinstance(root.plan,HypothesisPlan) else root.plan
        leaves={f"arm-{i:03d}":spec for i,spec in enumerate(benchmark.experiments)}
        if scope not in leaves:
            raise IncompatibleRuns("Select an explicit metric-bearing benchmark arm scope")
        return plan,leaves[scope]
    if scope!="root":
        raise IncompatibleRuns("Single research run uses root scope")
    return plan,root


def _load(store: ArtifactStore, selection: RunSelection, *, manifest=None) -> _Loaded:
    manifest=store.read_manifest(selection.run_id,selection.attempt) if manifest is None else manifest
    if manifest.run_id!=selection.run_id or (selection.attempt is not None and manifest.attempt!=selection.attempt):
        raise MissingEvidence("Manifest selection mismatch")
    plan,spec=_leaf(manifest,selection.scope)
    metric_stages=[stage["id"] for stage in plan["stages"]
                   if stage["scope"]==selection.scope and stage["kind"] in ("evaluate","portfolio-metrics")]
    if len(metric_stages)!=1:
        raise MissingEvidence("Selected scope does not declare exactly one result metrics stage")
    outputs=[item.artifact for item in manifest.outputs if
             item.attempt==manifest.attempt and item.stage_id==metric_stages[0] and item.artifact.kind=="metrics"]
    label=selection.label or f"{manifest.run_id[:10]} / {selection.scope} / attempt {manifest.attempt}"
    if not outputs:
        if manifest.status=="succeeded":
            raise MissingEvidence("Successful selected scope has no saved metrics")
        return _Loaded(selection,manifest,plan,spec,label,None)
    if len(outputs)!=1:
        raise MissingEvidence("Selected scope has ambiguous saved metrics")
    metric=store.read_record(outputs[0])
    if not isinstance(metric,MetricEvidence):
        raise MissingEvidence("Expected saved metric evidence")
    sources={ref.kind:store.read_record(ref) for ref in metric.sources}
    loaded=_Loaded(selection,manifest,plan,spec,label,metric,
                   sources.get("predictions"),sources.get("settled_labels"),sources.get("equity_ledger"))
    if loaded.prediction is not None and any(row.origin_at>spec.as_of for row in loaded.prediction.records):
        raise IncompatibleRuns("Saved prediction origin follows research cutoff")
    if loaded.labels is not None and loaded.labels.as_of>spec.as_of:
        raise IncompatibleRuns("Label settlement cutoff exceeds research cutoff")
    if loaded.equity is not None and loaded.equity.as_of>spec.as_of:
        raise IncompatibleRuns("Equity evidence exceeds research cutoff")
    if isinstance(spec.plan,BacktestPlan):
        policy=dict(plan["backtest_policies"])[selection.scope]["replay"]
        instant=lambda text:datetime.fromisoformat(text).astimezone(timezone.utc)
        start,end=instant(policy["start"]),instant(policy["end"])
        sessions=[session for session in policy["sessions"] if start<=instant(session["close_at"])<end]
        if not sessions or len(spec.plan.data.assets)!=1:
            raise IncompatibleRuns("Saved backtest policy has no complete single-asset valuation roster")
        asset=spec.plan.data.assets[0]
        points=(instant(sessions[0]["open_at"]),*(instant(s["close_at"]) for s in sessions))
        expected={(asset,left,right) for left,right in zip(points,points[1:])}
        if expected!={_key(row) for row in metric.cohort}:
            raise IncompatibleRuns("Saved metric cohort differs from declared full-session backtest roster")
    return loaded


def _policy(arm: _Loaded):
    """Compare policy plus actual input digests, not logical filenames."""
    if not isinstance(arm.spec.plan,BacktestPlan):
        return None
    policy=dict(dict(arm.plan["backtest_policies"])[arm.selection.scope])
    refs=dict(arm.manifest.inputs)
    identities={}
    for field,kind in (("open_quotes_ref","open_quotes"),("close_marks_ref","close_marks"),
                       ("corporate_actions_ref","corporate_actions")):
        value=policy.pop(field,None)
        if value is not None:
            key=f"external:{kind}:{value}"
            if key not in refs:
                raise MissingEvidence("Backtest policy lacks its saved execution evidence")
            identities[kind]=refs[key].digest
    return canonical({"policy":policy,"identities":identities})


def _evaluator_config(arm: _Loaded, record: MetricRecord):
    evaluators=getattr(arm.spec.plan,"evaluators",())
    if record.evaluator_id is not None:
        selected=[ref for ref in evaluators
                  if (ref.id,ref.version)==(record.evaluator_id,record.evaluator_version)]
        if len(selected)!=1:
            raise IncompatibleRuns("Saved metric evaluator identity is not uniquely declared in plan")
        return canonical(selected[0])
    # Older/engine-derived metric names may not include an explicit evaluator
    # identity. Then conservatively require the same declared evaluator set.
    return canonical(tuple(evaluators))


def _cohort_status(arm: _Loaded):
    return {} if arm.metric is None else {_key(row):row for row in arm.metric.cohort}


def _label_values(arm: _Loaded, keys):
    if arm.labels is None:
        return {}
    return {_key(row):(row.value,row.settled_at) for row in arm.labels.records if _key(row) in keys}


def _compatible(base: _Loaded, arm: _Loaded, warnings: list[str]) -> bool:
    """Reject incompatible expected experiments; return whether saved deltas are safe."""
    if base.spec.calendar!=arm.spec.calendar or base.spec.as_of!=arm.spec.as_of:
        raise IncompatibleRuns("Research calendar or as-of cutoff differs")
    if base.spec.kind!=arm.spec.kind:
        raise IncompatibleRuns("Selected research workflow kinds differ")
    if getattr(base.spec.plan,"task",None)!=getattr(arm.spec.plan,"task",None):
        raise IncompatibleRuns("Task identity/configuration/horizon differs")
    if isinstance(base.spec.plan,BacktestPlan):
        if (base.spec.plan.data.assets!=arm.spec.plan.data.assets
                or base.spec.plan.data.interval!=arm.spec.plan.data.interval
                or base.spec.plan.currency!=arm.spec.plan.currency
                or base.spec.plan.initial_cash!=arm.spec.plan.initial_cash):
            raise IncompatibleRuns("Backtest asset, date scope, starting cash or currency differs")
        if _policy(base)!=_policy(arm):
            raise IncompatibleRuns("Backtest execution policy or quote/mark/action evidence differs")
    if arm.metric is None:
        warnings.append(f"{arm.label}: terminal {arm.manifest.status} run has no saved metrics; no delta.")
        return False
    a,b=base.metric,arm.metric
    if (a.evidence_kind,a.task,a.currency,a.calendar)!=(b.evidence_kind,b.task,b.currency,b.calendar):
        raise IncompatibleRuns("Metric evidence kind, task identity, currency or calendar differs")
    left,right=_cohort_status(base),_cohort_status(arm)
    if left.keys()!=right.keys():
        raise IncompatibleRuns("Expected asset/origin/target cohort differs")
    comparable=True
    if a.policy_sha256!=b.policy_sha256:
        if a.policy_sha256 is not None and b.policy_sha256 is not None:
            raise IncompatibleRuns("Frozen metric policies differ")
        warnings.append(f"{arm.label}: metric policy identity unavailable in one arm; no delta.")
        comparable=False
    elif a.policy_sha256 is None:
        warnings.append("Legacy metric policy identity unavailable in both arms; declared evaluator configuration checked.")
    if a.evidence_kind=="forecast":
        if base.labels is None or arm.labels is None or base.prediction is None or arm.prediction is None:
            raise MissingEvidence("Forecast metrics lack saved prediction/label evidence")
        if base.labels.as_of!=arm.labels.as_of or base.labels.as_of>base.spec.as_of:
            raise IncompatibleRuns("Label settlement cutoff differs or exceeds research cutoff")
        if _label_values(base,left)!=_label_values(arm,right):
            raise IncompatibleRuns("Saved actual label values, settlement or availability differ")
        if any(row.origin_at>arm.spec.as_of for row in arm.prediction.records):
            raise IncompatibleRuns("Saved prediction origin follows research cutoff")
    else:
        if base.equity is None or arm.equity is None:
            raise MissingEvidence("Portfolio metrics lack saved equity evidence")
        if (base.equity.asset,base.equity.as_of,base.equity.currency,
                base.equity.records[0].equity)!=(arm.equity.asset,arm.equity.as_of,arm.equity.currency,
                                                arm.equity.records[0].equity):
            raise IncompatibleRuns("Equity asset, valuation cutoff, currency or baseline differs")
        if base.equity.as_of>base.spec.as_of:
            raise IncompatibleRuns("Equity evidence exceeds research cutoff")
        if tuple(row.at for row in base.equity.records)!=tuple(row.at for row in arm.equity.records):
            warnings.append(f"{arm.label}: observed equity mark roster differs; no delta.")
            comparable=False
        if _policy(base) is None:
            warnings.append("Standalone portfolio evaluation has no saved matched execution policy; no certified delta.")
            comparable=False
    if {key for key,row in left.items() if row.status=="ok"}!={key for key,row in right.items() if row.status=="ok"}:
        warnings.append(f"{arm.label}: scored cohorts differ; saved metrics shown without deltas.")
        comparable=False
    return comparable


def _card(arm: _Loaded) -> ArmCard:
    counts={status:0 for status in ("ok","failed","skipped","pending")}
    if arm.metric:
        for record in arm.metric.cohort:
            counts[record.status]+=1
    failure=arm.manifest.record.latest_attempt.failure
    return ArmCard(arm.manifest.run_id,arm.manifest.attempt,arm.selection.scope,arm.label,
                   arm.manifest.status,failure.code if failure else None,
                   arm.metric.metrics if arm.metric else (),tuple(counts.items()))


def _delta(base: _Loaded, arm: _Loaded, comparable: bool) -> tuple[MetricDelta,...]:
    left={record.name:record for record in base.metric.metrics}
    right={record.name:record for record in arm.metric.metrics} if arm.metric else {}
    results=[]
    for name in sorted(left.keys() | right.keys()):
        a,b=left.get(name),right.get(name)
        record=a or b
        difference=improvement=None
        reason=None
        if a is None or b is None:
            reason="Metric absent from one saved arm"
        elif (a.unit,a.direction,a.evaluator_id,a.evaluator_version)!=(b.unit,b.direction,b.evaluator_id,b.evaluator_version):
            raise IncompatibleRuns(f"Saved metric definition differs: {name}")
        elif _evaluator_config(base,a)!=_evaluator_config(arm,b):
            raise IncompatibleRuns(f"Saved evaluator configuration differs: {name}")
        elif not comparable:
            reason="Saved scored evidence or execution assumptions are not matched"
        elif a.value is None or b.value is None:
            reason="Metric undefined in one saved arm"
        elif a.sample_count!=b.sample_count or a.sample_count==0:
            reason="Saved sample counts differ or are empty"
        else:
            candidate_delta=b.value-a.value
            if isfinite(candidate_delta):
                difference=candidate_delta
                improvement=difference if a.direction=="higher" else -difference
            else:
                reason="Difference not representable"
        results.append(MetricDelta(arm.label,name,record.unit,record.direction,
            a.value if a else None,b.value if b else None,a.sample_count if a else None,
            b.sample_count if b else None,difference,improvement,reason))
    return tuple(results)


def _cohort_rows(arms: tuple[_Loaded,...]) -> tuple[CohortRow,...]:
    rows=[]
    keys=tuple(sorted(_cohort_status(arms[0])))
    labels=_label_values(arms[0],set(keys))
    statuses=[_cohort_status(arm) for arm in arms]
    predictions=[{_key(row):row for row in arm.prediction.records} if arm.prediction else {}
                 for arm in arms]
    for key in keys:
        cells=[]
        for arm,status,prediction in zip(arms,statuses,predictions):
            item=status.get(key)
            pred=prediction.get(key)
            absent_status="skipped" if arm.manifest.status=="cancelled" else "failed"
            cells.append(CohortCell(arm.label,item.status if item else absent_status,
                                    item.reason if item else f"Run {arm.manifest.status} with no saved metric evidence",
                                    pred.value if pred else None,pred.quantiles if pred else ()))
        rows.append(CohortRow(*key,labels[key][0] if key in labels else None,tuple(cells)))
    return tuple(rows)


def _plots(arms: tuple[_Loaded,...], rows: tuple[CohortRow,...]) -> tuple[PlotSeries,...]:
    if arms[0].metric.evidence_kind=="portfolio":
        times=tuple(sorted({time for row in rows for time in (row.origin_at,row.target_end)}))
        results=[]
        for arm in arms:
            if arm.equity:
                observed={row.at:row.equity for row in arm.equity.records}
                results.append(PlotSeries(arm.equity.asset,arm.label,tuple(
                    PlotPoint(at,None,observed.get(at),"ok" if at in observed else "pending") for at in times)))
        return tuple(results)
    results=[]
    for asset in sorted({row.asset for row in rows}):
        selected=[row for row in rows if row.asset==asset]
        results.append(PlotSeries(asset,"Actual (saved labels)",tuple(
            PlotPoint(row.origin_at,row.target_end,row.actual,"ok" if row.actual is not None else "pending")
            for row in selected)))
        for index,arm in enumerate(arms):
            points=[]
            for row in selected:
                cell=row.cells[index]
                value=cell.prediction
                if value is None and cell.quantiles:
                    value=dict(cell.quantiles).get(.5)
                points.append(PlotPoint(row.origin_at,row.target_end,value,cell.status))
            results.append(PlotSeries(asset,arm.label,tuple(points)))
    return tuple(results)


def compare_runs(store: ArtifactStore, baseline: RunSelection,
                 candidates: Iterable[RunSelection]) -> ComparisonReport:
    """Read selected immutable attempt evidence and compare saved metrics only."""
    candidates=tuple(candidates)
    if not candidates:
        raise ComparisonError("At least one candidate required")
    manifests={}
    arms=[]
    for selection in (baseline,*candidates):
        key=selection.run_id,selection.attempt
        if key not in manifests:
            manifests[key]=store.read_manifest(*key)
        arms.append(_load(store,selection,manifest=manifests[key]))
    return _compare_loaded(tuple(arms))


def _compare_loaded(arms: tuple[_Loaded,...]) -> ComparisonReport:
    """Use already verified terminal manifests within one comparison/finalization."""
    if len({(arm.manifest.run_id,arm.manifest.attempt,arm.selection.scope) for arm in arms})!=len(arms):
        raise ComparisonError("Duplicate comparison arm")
    if len({arm.label for arm in arms})!=len(arms):
        raise ComparisonError("Comparison labels must be unique")
    base=arms[0]
    if base.metric is None:
        raise MissingEvidence("Baseline has no saved metric evidence")
    warnings=["Uncertainty not estimated: this report reads saved metrics without statistical recomputation."]
    if base.manifest.status!="succeeded":
        warnings.append(f"{base.label}: run ended {base.manifest.status}; only saved scope evidence is shown.")
    deltas=[]
    for arm in arms[1:]:
        if arm.manifest.status!="succeeded" and arm.metric:
            warnings.append(f"{arm.label}: run ended {arm.manifest.status}; only saved scope evidence is shown.")
        comparable=_compatible(base,arm,warnings)
        deltas.extend(_delta(base,arm,comparable))
    rows=_cohort_rows(arms)
    return ComparisonReport(base.metric.evidence_kind,base.metric.calendar,base.label,
                            tuple(_card(arm) for arm in arms),rows,tuple(deltas),
                            _plots(arms,rows),tuple(dict.fromkeys(warnings)))


def render_svg(report: ComparisonReport, *, asset: str | None = None) -> str:
    """Deterministic saved-evidence SVG, with gaps rather than imputed values."""
    assets={series.asset for series in report.plot_series}
    if asset is None:
        if len(assets)!=1:
            raise ComparisonError("Select exactly one asset for the plot")
        asset=next(iter(assets))
    series=tuple(item for item in report.plot_series if item.asset==asset)
    if not series:
        raise MissingEvidence("No saved plot series for asset")
    keys=sorted({(point.at,point.target_end or point.at) for item in series for point in item.points})
    values=[point.value for item in series for point in item.points if point.value is not None]
    left,right,top,bottom=90,950,100,500
    span=max((abs(value) for value in values),default=1.0) or 1.0
    low,high=(min(values)/span,max(values)/span) if values else (0.,1.)
    if low==high:
        low-=.05;high+=.05
    lookup={key:i for i,key in enumerate(keys)}
    colors=("#2458a6","#157f78","#9b6bd3","#b65d35","#637083")
    title=f"Saved {'equity' if report.evidence_kind=='portfolio' else 'prediction and label'} evidence — {asset}"
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="590" viewBox="0 0 1000 590">',
           '<rect width="1000" height="590" fill="#f8fafc"/>',
           '<g font-family="Arial,sans-serif" fill="#15273d">',
           f'<text x="40" y="32" font-size="22" font-weight="bold">{escape(title)}</text>',
           '<text x="40" y="55" font-size="14">Saved values only; missing evidence is not interpolated.</text>']
    for i in range(5):
        y=top+(bottom-top)*i/4
        value=Decimal(str(high-(high-low)*i/4))*Decimal(str(span))
        lines.extend((f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#cfd8e3"/>',
                      f'<text x="{left-8}" y="{y+5}" font-size="12" text-anchor="end">{value:.5g}</text>'))
    for i,item in enumerate(series):
        color=colors[i%len(colors)]
        chunks=[];current=[]
        for point in item.points:
            if point.value is None:
                if current: chunks.append(current);current=[]
                continue
            x=left+(right-left)*lookup[(point.at,point.target_end or point.at)]/max(1,len(keys)-1)
            y=bottom-(bottom-top)*(point.value/span-low)/(high-low)
            current.append((x,y))
        if current: chunks.append(current)
        for chunk in chunks:
            if len(chunk)==1:
                x,y=chunk[0]
                lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')
            else:
                coords=" ".join(f"{x:.2f},{y:.2f}" for x,y in chunk)
                lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        lines.append(f'<text x="{left+(i%3)*280}" y="{70+(i//3)*14}" font-size="11" fill="{color}">{escape(item.label[:48])}</text>')
    if keys:
        lines.append(f'<text x="{left}" y="530" font-size="12">{keys[0][0].date().isoformat()}</text>')
        lines.append(f'<text x="{right}" y="530" font-size="12" text-anchor="end">{keys[-1][0].date().isoformat()}</text>')
    if not values:
        lines.append('<text x="500" y="300" text-anchor="middle">No saved numeric evidence</text>')
    lines.append("</g></svg>")
    return "\n".join(lines)+"\n"

"""Trusted local backtest stage adapters; frozen evidence, no live orders."""
from dataclasses import fields
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from typing import Mapping

from ...components.evaluators.reference import PortfolioScores
from ...components.features import SMA, EMA, RSI, MACD, LaggedReturn, VolumeSMA
from ...components.strategies import BuyAndHold, Cash, SMALongCash
from ...core.contracts import DatasetSnapshot, Feature, Signal, Strategy, Evaluator
from ...core.research_spec import BacktestPlan, BenchmarkPlan, HypothesisPlan
from ..artifacts.records import (DatasetBindingEvidence, DatasetProvenance, EquityEvidence, EquityRecord,
                                 CohortRecord, MetricRecord, MetricEvidence, canonical, plain, utc)
from ..artifacts.store import ArtifactStore
from ..pit import fetch_snapshot, parse_snapshot, snapshot_rows
from ..evaluation.policies import portfolio_metric_policy
from ..runtime.planner import BacktestPolicy, ExecutionPlan
from .accounting import (AccountingConfig, AccountingResult, CorporateAction, CloseMark, OpenQuote,
                         IntentDisposition, LedgerPoint, SimulatedFill, simulate_accounting)
from .metrics import evaluate_portfolio, valuation_sessions
from .replay import ScheduledIntent, replay, replay_requests


def _hash(value):
    return sha256(canonical(value)).hexdigest()


def leaf_spec(plan, scope):
    spec=plan.spec
    if isinstance(spec.plan,(BenchmarkPlan,HypothesisPlan)):
        benchmark=spec.plan.benchmark if isinstance(spec.plan,HypothesisPlan) else spec.plan
        return benchmark.experiments[int(scope.removeprefix("arm-"))]
    if scope!="root":
        raise ValueError("Expected root leaf scope")
    return spec


def _policy(plan, scope):
    return dict(plan.backtest_policies)[scope]


def _provider_scope(snapshot, spec):
    metadata=snapshot.metadata
    ref=spec.plan.data.dataset
    if (metadata is None or metadata.provider_id!=ref.id or metadata.calendar!=spec.calendar
            or ref.parameters.get("license",metadata.license)!=metadata.license):
        raise ValueError("Frozen snapshot provider, calendar or license differs from spec")
    for name in ("source_revision","source_sha256"):
        if name in ref.parameters and getattr(metadata,name)!=ref.parameters[name]:
            raise ValueError(f"Frozen snapshot metadata differs: {name}")
    for name,field in (("price_unit","close"),("volume_unit","volume")):
        if name in ref.parameters and metadata.units.get(field)!=ref.parameters[name]:
            raise ValueError("Frozen snapshot units differ from spec")


class FrozenReplayProvider:
    """Exactly the predeclared requests; never fall back to mutable provider."""
    def __init__(self, snapshots):
        self.rows={snapshot.request:snapshot for snapshot in snapshots}
        if len(self.rows)!=len(snapshots):
            raise ValueError("Duplicate frozen replay request")

    def snapshot(self, request):
        try:
            return self.rows[request]
        except KeyError:
            raise ValueError("Replay attempted a request outside frozen binding") from None


def _provenance(spec, snapshots, scope):
    ref=spec.plan.data.dataset
    return tuple(sorted((DatasetProvenance(f"dataset:{scope}.bind-data",ref.id,ref.version,
                 _hash(snapshot.request),snapshot.metadata.snapshot_sha256,snapshot.metadata.source_sha256,
                 snapshot.metadata.source_revision,snapshot.metadata.license,snapshot.metadata.calendar,
                 snapshot.request.as_of) for snapshot in snapshots),key=lambda row:(row.input_key,row.request_sha256)))


def resolve_replay_snapshots(provider, policy:BacktestPolicy, spec):
    """Explicit caller-authorized resolution outside executor, once per causal origin."""
    policy.check_spec(spec)
    result=[]
    for request,closes in replay_requests(policy.replay):
        snapshot,_=fetch_snapshot(provider,request,closes)
        _provider_scope(snapshot,spec)
        result.append(snapshot)
    if not result:
        raise ValueError("Backtest requires at least one causal decision snapshot")
    return tuple(result)


def persist_replay_binding(store, plan:ExecutionPlan, scope, snapshots):
    spec=leaf_spec(plan,scope)
    policy=_policy(plan,scope)
    snapshots=tuple(snapshots)
    _validate_snapshots(snapshots,policy,spec)
    payload={"schema":"replay-v1","policy_sha256":policy.fingerprint(),
             "dataset":plain(spec.plan.data.dataset),"snapshots":plain(snapshots)}
    return store.put("dataset_binding",DatasetBindingEvidence(_provenance(spec,snapshots,scope),_hash(payload),payload))


def _validate_snapshots(snapshots, policy, spec):
    requests=replay_requests(policy.replay)
    if len(snapshots)!=len(requests) or not snapshots:
        raise ValueError("Frozen replay request roster mismatch")
    for snapshot,(request,closes) in zip(snapshots,requests):
        snapshot_rows(snapshot,request,closes)
        _provider_scope(snapshot,spec)


def _parse_intent(raw):
    signal=raw["signal"]
    return ScheduledIntent(Signal(signal["asset"],utc(signal["decision_at"]),signal["target_weight"]),
                           utc(raw["execution_at"]) if raw["execution_at"] else None)


def _parse_cls(cls, raw, time_fields):
    if not isinstance(raw, Mapping) or set(raw)!={f.name for f in fields(cls)}:
        raise ValueError(f"Invalid {cls.__name__} fields")
    return cls(**{key:utc(value) if key in time_fields else value for key,value in raw.items()})


def _equity(result, calendar):
    return EquityEvidence(result.config.asset,calendar,result.config.currency,result.config.as_of,
        tuple(EquityRecord(point.at,point.available_at,float(point.equity),float(point.turnover),
                           float(point.costs),float(point.exposure),float(point.fees),float(point.slippage))
              for point in result.ledger),plain(result))


def _restore_accounting(evidence, policy):
    raw=evidence.accounting_payload
    if raw is None:
        raise ValueError("Portfolio metric stage requires complete accounting evidence")
    account=_parse_cls(AccountingConfig,raw["config"],{"as_of"})
    if account!=policy.accounting or evidence.calendar!=policy.replay.calendar:
        raise ValueError("Accounting artifact differs from exact policy")
    ledger=[]
    for row in raw["ledger"]:
        if set(row)!={f.name for f in fields(LedgerPoint)}:
            raise ValueError("Ledger field mismatch")
        ledger.append(LedgerPoint(**{k:utc(v) if k in ("at","available_at") else Decimal(v) if v is not None else None
                                     for k,v in row.items()}))
    fills=[]
    for row in raw["fills"]:
        if set(row)!={f.name for f in fields(SimulatedFill)}:
            raise ValueError("Fill field mismatch")
        fills.append(SimulatedFill(**{k:utc(v) if k in ("at","decision_at") else v if k in ("asset","side")
                                     else Decimal(v) for k,v in row.items()}))
    dispositions=tuple(IntentDisposition(_parse_intent(row["intent"]),row["status"]) for row in raw["dispositions"])
    result=AccountingResult(account,tuple(fills),tuple(ledger),dispositions)
    if canonical(_equity(result,evidence.calendar))!=canonical(evidence):
        raise ValueError("Restored accounting evidence differs from its exact projection")
    return result


_REFERENCE={cls.manifest.id:cls for cls in (SMA,EMA,RSI,MACD,LaggedReturn,VolumeSMA,BuyAndHold,Cash,SMALongCash,PortfolioScores)}


def reference_backtest_component(ref):
    if ref.id not in _REFERENCE or ref.version!="0.1.0":
        raise ValueError("No trusted backtest reference component")
    return _REFERENCE[ref.id](**dict(ref.parameters))


def _trusted(ref, component, protocol):
    manifest=getattr(component,"manifest",None)
    if not isinstance(component,protocol) or manifest is None or (manifest.family,manifest.id,manifest.version)!=(ref.kind,ref.id,ref.version):
        raise ValueError("Trusted backtest component identity mismatch")
    for key,value in ref.parameters.items():
        if not hasattr(component,key) or canonical(getattr(component,key))!=canonical(value):
            raise ValueError("Trusted backtest component parameter mismatch")
    return component


class BacktestHandlers:
    def __init__(self,store:ArtifactStore,*,resolve_component=reference_backtest_component):
        self.store=store
        self.resolve_component=resolve_component

    def handlers(self):
        return {"bind-data":self.bind_data,"replay-intents":self.replay_intents,
                "simulate-accounting":self.accounting,"portfolio-metrics":self.metrics}

    def _output(self,kind,payload):
        return {"result":self.store.artifact_value(self.store.put(kind,payload))}

    def _binding(self,value,context):
        if value is None or value.kind!="dataset_binding" or value.digest!=context.dataset_binding_digest:
            raise ValueError("Replay input differs from exact scoped binding")
        spec=leaf_spec(context.plan,context.stage.scope)
        policy=_policy(context.plan,context.stage.scope)
        evidence=self.store.read_record(self.store.resolve("dataset_binding",value.digest))
        raw=evidence.binding_payload
        if (raw is None or set(raw)!={"schema","policy_sha256","dataset","snapshots"}
                or raw["schema"]!="replay-v1" or raw["policy_sha256"]!=policy.fingerprint()
                or canonical(raw["dataset"])!=canonical(spec.plan.data.dataset)):
            raise ValueError("Frozen replay binding differs from spec/policy")
        snapshots=tuple(parse_snapshot(row) for row in raw["snapshots"])
        _validate_snapshots(snapshots,policy,spec)
        if _provenance(spec,snapshots,context.stage.scope)!=evidence.snapshots:
            raise ValueError("Replay binding provenance mismatch")
        return FrozenReplayProvider(snapshots)

    def bind_data(self,stage,inputs,context):
        self._binding(context.resolved_dataset,context)
        return {"result":context.resolved_dataset}

    def replay_intents(self,stage,inputs,context):
        provider=self._binding(inputs["dataset"],context)
        policy=_policy(context.plan,stage.scope)
        features=tuple(_trusted(ref,self.resolve_component(ref),Feature) for ref in stage.plugins if ref.kind=="feature")
        ref=next(ref for ref in stage.plugins if ref.kind=="strategy")
        strategy=_trusted(ref,self.resolve_component(ref),Strategy)
        intents=replay(provider,features,strategy,policy.replay)
        context.check()
        return self._output("scheduled_intents",{"binding_digest":inputs["dataset"].digest,
                              "policy_sha256":policy.fingerprint(),"intents":plain(intents)})

    def _external(self,value,expected,kind,cls,time_fields):
        if value.kind!=kind or value.digest!=expected:
            raise ValueError("External backtest evidence digest differs from compiled policy")
        raw=self.store.read_record(self.store.resolve(kind,value.digest))
        if not isinstance(raw, list):
            raise ValueError("Expected explicit external evidence array")
        return tuple(_parse_cls(cls,row,time_fields) for row in raw)

    def accounting(self,stage,inputs,context):
        policy=_policy(context.plan,stage.scope)
        raw=self.store.read_record(self.store.resolve("scheduled_intents",inputs["intents"].digest))
        if (raw["binding_digest"]!=context.dataset_binding_digest or raw["policy_sha256"]!=policy.fingerprint()):
            raise ValueError("Scheduled intents differ from scope/policy")
        intents=tuple(_parse_intent(row) for row in raw["intents"])
        opens=self._external(inputs["open_quotes"],policy.open_quotes_ref,"open_quotes",OpenQuote,{"at","available_at"})
        marks=self._external(inputs["close_marks"],policy.close_marks_ref,"close_marks",CloseMark,{"at","available_at"})
        actions=self._external(inputs["corporate_actions"],policy.corporate_actions_ref,"corporate_actions",
                  CorporateAction,{"effective_at","available_at"}) if policy.corporate_actions_ref else ()
        result=simulate_accounting(valuation_sessions(policy.replay),intents,opens,marks,policy.accounting,corporate_actions=actions)
        context.check()
        return self._output("equity_ledger",_equity(result,policy.replay.calendar))

    def metrics(self,stage,inputs,context):
        policy=_policy(context.plan,stage.scope)
        ref=self.store.resolve("equity_ledger",inputs["equity"].digest)
        evidence=self.store.read_record(ref)
        result=_restore_accounting(evidence,policy)
        evaluators=tuple(_trusted(ref,self.resolve_component(ref),Evaluator) for ref in stage.plugins)
        reference=tuple(evaluator for evaluator in evaluators if evaluator.manifest.id=="reference/portfolio-scores")
        if len(reference)!=1:
            raise ValueError("Explicit reviewed reference portfolio evaluator required")
        report=evaluate_portfolio(result,valuation_sessions(policy.replay),policy.annualization,reference[0],
                                  additional_evaluators=tuple(e for e in evaluators if e not in reference))
        if not report.complete:
            raise ValueError("Incomplete backtest valuation periods")
        cohort=tuple(CohortRecord(evidence.asset,left.at,right.at) for left,right in zip(evidence.records,evidence.records[1:]))
        units={"total_return":("fraction","higher"),"cagr":("annualized fraction","higher"),
               "sharpe":("ratio","higher"),"period_volatility":("fraction per period","lower"),
               "annualized_volatility":("annualized fraction","lower"),"max_drawdown":("positive fraction","lower"),
               "mean_close_exposure":("fraction","lower"),"turnover":("sum of traded-notional fractions","lower")}
        for name in ("fees","slippage","costs","dividend_income","cash_yield"):
            units[name]=(evidence.currency,"higher" if name in ("dividend_income","cash_yield") else "lower")
        values=[]
        reported={**report.metrics,"volatility":report.metrics["period_volatility"]}
        units["volatility"]=(f"fraction per {reference[0].period}","lower")
        for name,value in reported.items():
            unit,direction=units[name]
            values.append(MetricRecord(name,value,unit,direction,len(cohort),
                 "undefined under portfolio metric conventions" if value is None else None,
                 reference[0].manifest.id,reference[0].manifest.version))
        for evaluator in evaluators:
            if evaluator in reference: continue
            definitions={d.name:d for d in evaluator.metadata.metrics}
            for name,value in report.additional_metrics.items():
                if name in definitions:
                    d=definitions[name]
                    values.append(MetricRecord(name,value,d.unit,d.direction,len(cohort),None,evaluator.manifest.id,evaluator.manifest.version))
        if len(values)!=len(reported)+len(report.additional_metrics):
            raise ValueError("Additional evaluator metric metadata mismatch")
        policy_payload=portfolio_metric_policy(leaf_spec(context.plan,stage.scope).plan,policy)
        return self._output("metrics",MetricEvidence("portfolio",cohort,tuple(values),(ref,),evidence.calendar,
                             currency=evidence.currency,policy_sha256=_hash(policy_payload),policy=policy_payload))

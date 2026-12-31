"""Trusted default local stage composition, not a second execution engine."""
from types import MappingProxyType
from ...core.research_spec import BacktestPlan, EvaluatePlan
from ..backtest.handlers import BacktestHandlers, leaf_spec, reference_backtest_component
from ..evaluation.independent import ForecastEvaluationHandler, evaluation_runtime_sha256
from ..evaluation.policies import portfolio_metric_policy
from ..training.handlers import ForecastHandlers, reference_component


def reference_handlers(store, code_sha256, registry, *, evaluation_policy=None):
    """Reviewed local handler dispatch. No entry-point loading or data fetching."""
    identity=evaluation_runtime_sha256(code_sha256,evaluation_policy) if evaluation_policy is not None else code_sha256
    forecast=ForecastHandlers(store,code_sha256=identity,registry=registry)
    backtest=BacktestHandlers(store)
    handlers={**forecast.handlers(),**backtest.handlers()}
    def bind(stage,inputs,context):
        leaf=leaf_spec(context.plan,stage.scope)
        target=backtest if isinstance(leaf.plan,BacktestPlan) else forecast
        return target.bind_data(stage,inputs,context)
    handlers["bind-data"]=bind

    def evaluate(stage,inputs,context):
        leaf=leaf_spec(context.plan,stage.scope).plan
        if not isinstance(leaf,EvaluatePlan):
            raise ValueError("Expected evaluation leaf")
        if leaf.evidence_kind=="portfolio":
            from ...core.contracts import EquityPoint, EvaluationContext
            from ..artifacts.records import CohortRecord, MetricRecord, MetricEvidence, canonical, plain
            from hashlib import sha256
            spec=leaf_spec(context.plan,stage.scope)
            value=inputs["equity"]
            if value.digest!=leaf.equity:
                raise ValueError("Equity artifact differs from exact evaluation plan")
            ref=store.resolve("equity_ledger",value.digest)
            equity=store.read_record(ref)
            if equity.as_of!=spec.as_of or equity.calendar!=spec.calendar:
                raise ValueError("Equity cutoff/calendar differs from spec")
            points=tuple(EquityPoint(row.at,row.equity,row.turnover,row.costs) for row in equity.records)
            cohort=tuple(CohortRecord(equity.asset,a.at,b.at) for a,b in zip(equity.records,equity.records[1:]))
            metrics=[]
            for component in leaf.evaluators:
                evaluator=reference_backtest_component(component)
                if getattr(evaluator,"currency",None)!=equity.currency:
                    raise ValueError("Portfolio evaluator currency mismatch")
                results=evaluator.evaluate(EvaluationContext(spec.as_of,equity=points))
                definitions={item.name:item for item in evaluator.metadata.metrics}
                for name,value in results.values.items():
                    definition=definitions[name]
                    metrics.append(MetricRecord(name,value,definition.unit,definition.direction,len(cohort),
                                                evaluator_id=component.id,evaluator_version=component.version))
            policy=portfolio_metric_policy(leaf)
            policy_digest=sha256(canonical(policy)).hexdigest()
            evidence=MetricEvidence("portfolio",cohort,tuple(metrics),(ref,),equity.calendar,currency=equity.currency,
                                    policy_sha256=policy_digest,policy=policy)
            return {"result":store.artifact_value(store.put("metrics",evidence))}
        if evaluation_policy is None:
            raise ValueError("Explicit frozen forecast evaluation policy is required")
        if len(leaf.evaluators)!=1:
            raise ValueError("Reference evaluation requires one reviewed evaluator")
        # Use the existing forecast evaluator implementation, not a duplicate.
        from ...components.evaluators import ReturnErrors, DirectionScores, QuantileScores
        classes={cls.manifest.id:cls for cls in (ReturnErrors,DirectionScores,QuantileScores)}
        ref=leaf.evaluators[0]
        if ref.id not in classes:
            raise ValueError("No trusted reference forecast evaluator")
        handler=ForecastEvaluationHandler(store,evaluation_policy,code_sha256,classes[ref.id](**dict(ref.parameters)))
        return handler(stage,inputs,context)
    handlers["evaluate"]=evaluate

    def collect(stage,inputs,context):
        arms=[]
        for name,value in sorted(inputs.items()):
            reference=store.resolve(value.kind,value.digest)
            arms.append({"scope":name,"artifact":reference})
        # Terminal metric artifacts remain authoritative. This collector is
        # only a scoped collection: comparison requires verified manifests
        # after execution, and a hypothesis requires an explicit protocol.
        return {"result":store.artifact_value(store.put(stage.outputs[0].kind,{
            "status":"collected-not-compared","plan_sha256":context.plan.fingerprint(),"arms":arms}))}
    handlers["benchmark-collect"]=collect

    def hypothesis(stage,inputs,context):
        value=inputs["comparison"]
        ref=store.resolve(value.kind,value.digest)
        return {"result":store.artifact_value(store.put("hypothesis_report",{
            "status":"pending-preregistered-finalization","comparison":ref,
            "plan_sha256":context.plan.fingerprint()}))}
    handlers["hypothesis-report"]=hypothesis
    return MappingProxyType(handlers)

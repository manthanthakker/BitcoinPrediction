"""Tiny example extension: a researcher contributes one feature/model/codec.

All research execution, splitting, checkpoint validation, evaluation and
reporting are delegated to Finthesis. The synthetic fixture deliberately
changes regime in the holdout; it is not financial evidence.
"""
from dataclasses import dataclass,replace
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from math import exp,isfinite,log
from pathlib import Path
from statistics import fmean
from typing import ClassVar

from finthesis.components.datasets.local import FileBars
from finthesis.core.catalog import builtin_registry
from finthesis.core.contracts import (
    ComponentManifest,FeatureBatch,Observation,Prediction,PredictionBatch,TaskDefinition,
)
from finthesis.core.hypothesis import ArmRole,CohortKey
from finthesis.core.registry import Compatibility,ComponentDescriptor,Parameter
from finthesis.sdk import (
    BenchmarkPlan,Budget,ComponentRef,DataPlan,EvaluatePlan,EvaluationPolicy,
    ForecastPolicy,HypothesisPlan,InferPlan,ResearchClient,ResearchSpec,RunLink,
    RunSelection,TaskPlan,TimeRange,TrainPlan,to_jsonable,
)
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.evaluation.independent import (
    evaluation_runtime_sha256,paired_evaluation,persist_paired_report,
)
from finthesis.engine.evaluation.hypothesis import read_hypothesis_result
from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
from finthesis.engine.runtime.reference import reference_handlers
from finthesis.engine.training.handlers import ForecastHandlers,reference_component
from finthesis.engine.training.materialize import ForecastOrigin
from finthesis.engine.training.splits import FoldWindow,SplitSchedule

START=datetime(2025,1,1,tzinfo=timezone.utc)
DAY=timedelta(days=1)
ASSET="SYNTH"
VERSION="0.1.0"
TASK=TaskPlan(ComponentRef("task","finthesis/log-return",VERSION),1,"utc_day","close")
BUDGET=Budget(60,1,0,False)
POLICY=EvaluationPolicy(START+60*DAY,block_length=2,bootstrap_resamples=100,minimum_origins=6)


def day(index):
    return START+index*DAY


class TrendSign:
    """Novel feature: trailing direction from only available close pairs."""
    manifest: ClassVar[ComponentManifest]=ComponentManifest(
        "notebook/trend-sign","feature",VERSION,"Last observed close direction","MIT",("point-in-time",))
    def transform(self,context):
        previous={}
        output=[]
        for row in sorted(context.observations,key=lambda item:(item.asset,item.observed_at)):
            old=previous.get(row.asset)
            if old is not None:
                sign=float(row.values["close"]>old.values["close"])
                output.append(Observation(row.asset,row.observed_at,max(row.available_at,old.available_at),
                                          {"trend_sign":sign}))
            previous[row.asset]=row
        return FeatureBatch(tuple(output))


@dataclass(frozen=True)
class BucketState:
    task: TaskDefinition
    cutoff: datetime
    means: tuple[float,float,float]  # unconditional, down, up


class BucketMean:
    """Tiny custom model: empirically learn mean return per trailing-sign bucket."""
    manifest=ComponentManifest("notebook/bucket-mean","model",VERSION,"Train-only conditional mean return",
                               "MIT",("point","trainable"))
    def __init__(self,use_feature=True):
        if type(use_feature) is not bool:
            raise ValueError("Expected boolean feature toggle")
        self.use_feature=use_feature
    def fit(self,context):
        values={(row.asset,row.observed_at):row.values for row in context.features.rows}
        all_values=[label.value for label in context.labels]
        if not all_values:
            raise ValueError("Empty training sample")
        buckets=[[],[]]
        if self.use_feature:
            for label in context.labels:
                sign=values[(label.asset,label.origin_at)]["trend_sign"]
                if sign not in (0.,1.):
                    raise ValueError("Expected binary sign")
                buckets[int(sign)].append(label.value)
        mean=fmean(all_values)
        return BucketState(context.task,context.cutoff,(mean,*(fmean(bucket) if bucket else mean for bucket in buckets)))
    def predict(self,state,context):
        if not isinstance(state,BucketState) or state.task!=context.task or state.cutoff>context.origin_at:
            raise ValueError("Invalid fitted state")
        values={row.asset:row.values for row in context.features.rows}
        return PredictionBatch(tuple(Prediction(asset,context.origin_at,end,
            value=state.means[1+int(values[asset]["trend_sign"])] if self.use_feature else state.means[0])
            for asset,end in sorted(context.target_ends.items())))


class BucketCodec:
    """Explicit finite JSON state, not pickle or executable code."""
    id,version="notebook/bucket-json",1
    model_id,model_version=BucketMean.manifest.id,VERSION
    def encode(self,state,task,cutoff):
        if state.task!=task or state.cutoff!=cutoff:
            raise ValueError("Invalid fit state")
        payload={"means":list(state.means)}
        self.decode(payload,task,cutoff)
        return payload
    def decode(self,payload,task,cutoff):
        if set(payload)!={"means"} or len(payload["means"])!=3:
            raise ValueError("Invalid checkpoint")
        if any(type(value) not in (int,float) or not isfinite(value) for value in payload["means"]):
            raise ValueError("Nonfinite checkpoint")
        return BucketState(task,cutoff,tuple(float(value) for value in payload["means"]))


def registered_client(root):
    registry=builtin_registry()
    registry.register(ComponentDescriptor(TrendSign.manifest,"examples.notebooks.workflow:TrendSign",
                       compatibility=Compatibility(required_fields=("close",),provided_fields=("trend_sign",))))
    registry.register(ComponentDescriptor(BucketMean.manifest,"examples.notebooks.workflow:BucketMean",
        (Parameter("use_feature","boolean",default=True),),
        compatibility=Compatibility(task_outputs=("point",),supported_tasks=(TASK.component.id,),
                                    checkpoint="required")))
    def resolve(ref):
        classes={TrendSign.manifest.id:TrendSign,BucketMean.manifest.id:BucketMean}
        if ref.id in classes and ref.version==VERSION:
            return classes[ref.id](**dict(ref.parameters))
        return reference_component(ref)
    # Bind the exact example and framework source, not a random or mutable ID.
    framework=Path(__import__("finthesis").__file__).parent
    digest=sha256(Path(__file__).read_bytes())
    for path in sorted(framework.rglob("*.py")):
        digest.update(path.relative_to(framework).as_posix().encode()+b"\0"+path.read_bytes())
    code=digest.hexdigest()
    runtime=evaluation_runtime_sha256(code,POLICY)
    root=Path(root)
    store=ArtifactStore(root/"artifacts")
    handlers=dict(reference_handlers(store,code,registry,evaluation_policy=POLICY))
    handlers.update(ForecastHandlers(store,code_sha256=runtime,registry=registry,resolve_component=resolve,
                                     codecs={(BucketMean.manifest.id,VERSION):BucketCodec()}).handlers())
    return ResearchClient(registry,LocalExecutor(LocalRunStore(root/"runtime"),registry,handlers,
                                                 code_sha256=runtime),store)


def custom_data(root,use_feature):
    """Synthetic CSV authored by the researcher; no external file or network."""
    path=Path(root)/"synthetic.csv"
    path.parent.mkdir(parents=True,exist_ok=True)
    lines=["asset,observed_at,available_at,open,high,low,close,volume"]
    price=100.
    for index in range(60):
        sign=(1 if (index//6)%2==0 else -1) if index<40 else (1 if index%2==0 else -1)
        price*=exp(.01*sign)
        at=day(index).isoformat()
        lines.append(f"{ASSET},{at},{at},{price:.12f},{price:.12f},{price:.12f},{price:.12f},100")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    params={"path":str(path),"source_revision":"synthetic-regime-v1","license":"MIT",
            "price_unit":"synthetic price","volume_unit":"synthetic units"}
    return (DataPlan(ComponentRef("dataset","finthesis/local-bars",VERSION,params),TimeRange(day(0),day(60)),(ASSET,),
                     (ComponentRef("feature",TrendSign.manifest.id,VERSION),) if use_feature else ()),
            FileBars(**params))


def spec(plan,budget=BUDGET):
    return ResearchSpec(day(60),"UTC","utc_daily",42,budget,plan)


def _output(submission,kind,scope="root"):
    if submission.record.status!="succeeded" or submission.manifest is None:
        raise RuntimeError("Offline example run failed")
    return next(output.artifact for output in submission.manifest.outputs
                if output.stage_id.startswith(scope+".") and output.artifact.kind==kind)


def fit_and_infer(client,root,use_feature):
    data,provider=custom_data(root,use_feature)
    model=ComponentRef("model",BucketMean.manifest.id,VERSION,{"use_feature":use_feature})
    split=SplitSchedule(FoldWindow(day(1),day(26)),FoldWindow(day(26),day(33)),
                        FoldWindow(day(33),day(40)),FoldWindow(day(40),day(55)),day(60))
    training=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in range(1,55)),"utc_daily",split=split)
    trained_plan=client.plan(spec(TrainPlan(data,TASK,model)))
    binding=client.bind_forecast(trained_plan,"root",provider,training)
    trained=client.submit(trained_plan,{"dataset:root.bind-data":binding})
    checkpoint=_output(trained,"checkpoint")
    labels=_output(trained,"settled_labels")
    # Do not read the holdout label artifact before model inference.
    test=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in range(40,55)),"utc_daily")
    infer=client.plan(spec(InferPlan(data,TASK,model,"offline",checkpoint.digest)))
    bound=client.bind_forecast(infer,"root",provider,test)
    run=client.submit(infer,{"dataset:root.bind-data":bound,f"external:checkpoint:{checkpoint.digest}":checkpoint})
    return _output(run,"predictions"),labels,checkpoint


def persistence(client,root):
    data,provider=custom_data(root,False)
    test=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in range(40,55)),"utc_daily")
    plan=client.plan(spec(InferPlan(data,TASK,ComponentRef("model","finthesis/persistence",VERSION),"offline")))
    bound=client.bind_forecast(plan,"root",provider,test)
    return _output(client.submit(plan,{"dataset:root.bind-data":bound}),"predictions")


def evaluation_plan(prediction,labels):
    return spec(EvaluatePlan((ComponentRef("evaluator","reference/return-errors",VERSION),),
                            "forecast",prediction.digest,labels.digest,TASK))


def evaluate(client,prediction,labels):
    plan=client.plan(evaluation_plan(prediction,labels))
    return client.submit(plan,{f"external:predictions:{prediction.digest}":prediction,
                               f"external:settled_labels:{labels.digest}":labels})


def hypothesis(client,predictions,labels):
    """Register the scoring comparison before examining any held-out metrics."""
    specs=tuple(evaluation_plan(pred,labels) for pred in predictions)
    benchmark=BenchmarkPlan(specs,specs[0].fingerprint())
    plan=client.plan(spec(HypothesisPlan("Trailing sign lowers held-out MAE",benchmark,specs[1].fingerprint(),
                                        "mae","lower",.001),Budget(180,1,0,False)))
    arms=tuple(ArmRole(leaf.fingerprint(),role,label) for leaf,role,label in zip(
        plan.spec.plan.benchmark.experiments,("baseline","candidate","ablation"),
        ("Persistence","Trend-conditioned mean","Unconditional mean")))
    cohort=tuple(CohortKey(ASSET,day(i),day(i+1)) for i in range(40,55))
    bindings={f"external:predictions:{pred.digest}":pred for pred in predictions}
    bindings[f"external:settled_labels:{labels.digest}"]=labels
    protocol=client.freeze_hypothesis(plan,bindings,arms,cohort,evaluation_policy=POLICY)
    result=client.submit(plan,bindings)
    refs=tuple(_output(result,"metrics",f"arm-{i:03d}") for i in range(3))
    links=[RunLink(arms[0].spec_sha256,1)]
    for arm,metric in zip(arms[1:],refs[1:]):
        paired=persist_paired_report(client.artifacts,paired_evaluation(client.artifacts,refs[0],metric,POLICY))
        links.append(RunLink(arm.spec_sha256,1,paired))
    decision_ref=client.finalize_hypothesis(protocol,tuple(links))
    decision=read_hypothesis_result(client.artifacts,decision_ref)
    selections=tuple(RunSelection(result.record.run_id,scope=f"arm-{i:03d}",label=arm.label)
                     for i,arm in enumerate(arms))
    return decision_ref,decision,selections

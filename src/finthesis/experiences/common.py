"""Shared local interface code identity and explicitly synthetic demo binding."""
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path
import sys
from ..sdk import Budget,ComponentRef,DataPlan,InferPlan,ResearchSpec,TaskPlan,TimeRange,to_jsonable

def implementation_sha256():
    """Hash the actual package source; do not trust a caller's claimed revision."""
    root=Path(__file__).resolve().parents[1]
    digest=sha256(sys.version.encode())
    for file in sorted(root.rglob("*.py")):
        relative=file.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8,"big"));digest.update(relative)
        source=file.read_bytes()
        digest.update(len(source).to_bytes(8,"big"));digest.update(source)
    return digest.hexdigest()


def offline_demo_config(client):
    """Explicit deterministic fixture binding through SDK; no vendor data."""
    from ..components.datasets.local import SyntheticBars
    from ..sdk import ForecastPolicy
    from ..engine.training.materialize import ForecastOrigin
    start=datetime(2024,1,2,tzinfo=timezone.utc)
    end=start+timedelta(days=50)
    data=DataPlan(ComponentRef("dataset","finthesis/synthetic-bars","0.1.0"),
                  TimeRange(start,end),("BTC-USD",),())
    task=TaskPlan(ComponentRef("task","finthesis/log-return","0.1.0"),1,"utc_day","close")
    spec=ResearchSpec(end,"UTC","utc_daily",42,Budget(60,1,0,False),
                      InferPlan(data,task,ComponentRef("model","finthesis/persistence","0.1.0"),"offline"))
    plan=client.plan(spec)
    origins=tuple(ForecastOrigin(start+timedelta(days=i),start+timedelta(days=i)) for i in (35,40))
    binding=client.bind_forecast(plan,"root",SyntheticBars(),ForecastPolicy(origins,"utc_daily"))
    return {"schema_version":1,"spec":plan.spec.to_dict(),
            "bindings":{"dataset:root.bind-data":to_jsonable(binding)}}

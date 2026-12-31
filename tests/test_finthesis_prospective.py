"""Synthetic prospective workflow; controlled clock and mocked provider only."""
from dataclasses import replace
from datetime import datetime,timedelta,timezone
from math import log
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from finthesis.components.datasets.market_provider import AlpacaCapturedBars,CALENDAR
from finthesis.components.datasets.local import SessionCalendar
from finthesis.core.catalog import ALPACA_CAPTURED_BARS,builtin_registry
from finthesis.core.research_spec import Budget,ComponentRef,DataPlan,InferPlan,ResearchSpec,TaskPlan,TimeRange
from finthesis.core.validation import validate
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.evaluation.independent import EvaluationPolicy
from finthesis.engine.evaluation.settlement import settle_prospective
from finthesis.engine.inference.live import ProspectiveLedger,ProspectiveProtocol

NY=ZoneInfo("America/New_York")
CLOSES=tuple(datetime(2024,11,d,tzinfo=NY) for d in (2,5,6,7,8))
START=CLOSES[0]-timedelta(hours=1)
END=CLOSES[-1]+timedelta(hours=2)
ORIGINS=(CLOSES[1],CLOSES[2],CLOSES[3])
FINAL=CLOSES[-1]+timedelta(hours=1)
EPS=timedelta(microseconds=1)

def ref(kind,id,params=None):
    return ComponentRef(kind,id,"0.1.0",params or {})

def bar(close,value):
    return {"t":(close-timedelta(days=1)).isoformat(),"o":value,"h":value+1,"l":value-1,"c":value,"v":100}

class ProspectiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.cache=self.root/"cache"
        self.now=CLOSES[0]+timedelta(hours=1)
        self.pages=[]
        def transport(*args): return self.pages.pop(0)
        self.provider=AlpacaCapturedBars(cache_dir=self.cache,account_namespace="mock",calendar=
            SessionCalendar(CALENDAR,START,END,CLOSES),feed="iex",rights_confirmed=True,
            network_enabled=True,clock=lambda:self.now,transport=transport)
        self.registry=builtin_registry(); self.registry.register(ALPACA_CAPTURED_BARS)
        data=DataPlan(ref("dataset",ALPACA_CAPTURED_BARS.manifest.id,{"cache_dir":str(self.cache),
                     "account_namespace":"mock","feed":"iex","rights_confirmed":True,
                     "calendar":{"id":CALENDAR,"start":START.isoformat(),"end":END.isoformat(),
                                 "closes":[x.isoformat() for x in CLOSES]}}),
                     TimeRange(START,FINAL),("QQQ",),())
        task=TaskPlan(ref("task","finthesis/log-return"),1,"session","close")
        spec=ResearchSpec(FINAL,"UTC",CALENDAR,42,Budget(60,1,0,False),
                          InferPlan(data,task,ref("model","finthesis/persistence"),"live"))
        validated=validate(spec,self.registry)
        self.assertTrue(validated.valid,validated)
        self.protocol=ProspectiveProtocol(validated.spec,ORIGINS,600,CLOSES,"a"*64,EvaluationPolicy(FINAL))
        self.store=ArtifactStore(self.root/"artifacts")
        self.ledger=ProspectiveLedger(self.store,self.protocol,clock=lambda:self.now)
        self.clockpatch=patch("finthesis.engine.runtime.executor._now",
                    side_effect=lambda:self.now.astimezone(timezone.utc).isoformat())
        self.clockpatch.start(); self.addCleanup(self.clockpatch.stop)

    def capture(self,start,end,values):
        self.pages=[{"bars":{"QQQ":[bar(close,value) for close,value in values]},"next_page_token":None}]
        return self.provider.capture(assets=("QQQ",),start=start,end=end,key_id="mock-key",secret_key="mock-secret")

    def test_final_sealed_settlement_skipped_pending_and_resume(self):
        reg=self.ledger.register(authorized=True)
        self.assertEqual(reg,self.ledger.register(authorized=True))
        close=ORIGINS[0]
        self.now=close+timedelta(minutes=1)
        self.capture(START,close+EPS,((CLOSES[0],100),(close,110)))
        with patch.object(self.provider,"transport",side_effect=AssertionError("No network during inference")):
            receipt=self.ledger.issue(close,self.provider,self.registry,authorized=True)
        self.assertEqual(receipt,self.ledger.receipt(close))
        with patch.object(self.provider,"snapshot",side_effect=AssertionError("no refetch on resume")):
            self.assertEqual(receipt,self.ledger.issue(close,self.provider,self.registry,authorized=True))
        with self.assertRaisesRegex(ValueError,"sealed"):
            settle_prospective(self.ledger,self.provider,authorized=True)
        # Second origin: missed entirely. Third origin issued but target absent.
        target=ORIGINS[1]
        self.now=target+timedelta(minutes=1)
        self.capture(target,target+EPS,((target,121),))
        close=ORIGINS[2]
        self.now=close+timedelta(minutes=1)
        self.capture(START,close+EPS,tuple(zip(CLOSES[:4],(100,110,121,130))))
        second=self.ledger.issue(close,self.provider,self.registry,authorized=True)
        self.now=FINAL+timedelta(minutes=1)
        # A target download arriving after the frozen cutoff is not eligible
        # even when the final settlement process runs later.
        self.capture(CLOSES[-1],CLOSES[-1]+EPS,((CLOSES[-1],140),))
        with self.assertRaisesRegex(ValueError,"window"):
            self.ledger.issue(ORIGINS[1],self.provider,self.registry,authorized=True)
        with patch.object(self.provider,"transport",side_effect=AssertionError("No network during settlement")):
            result=settle_prospective(self.ledger,self.provider,authorized=True)
        self.assertEqual((result.committed_slots,result.missed_slots,result.historical_backfills),(2,1,0))
        labels=self.store.read_record(result.labels)
        self.assertEqual(len(labels.records),1)
        self.assertAlmostEqual(labels.records[0].value,log(121/110))
        target_ref,=result.target_snapshots
        self.assertEqual(self.store.read(target_ref)["kind"],"prospective_target_snapshot")
        evaluation=self.store.read(result.evaluation_report)["report"]
        self.assertEqual(dict(evaluation["status_counts"]),{"ok":1,"failed":0,"pending":1,"skipped":1})
        with patch.object(self.provider,"snapshot",side_effect=AssertionError("immutable settlement")):
            self.assertEqual(result,settle_prospective(self.ledger,self.provider,authorized=True))
        self.assertEqual(second,self.ledger.receipt(close))
        # Simulate a corrupted/substituted pointer to a separately valid
        # content-addressed artifact. Do not trust its self-checksum alone.
        from finthesis.engine.artifacts.records import canonical,plain
        pointer=self.ledger.folder/"settlement.json"
        original=pointer.read_bytes()
        forged_report=self.store.put("comparison",{"report_kind":"independent_evaluation",
                              "report":{**evaluation,"scored_count":99}})
        for forged in (replace(result,committed_slots=1,missed_slots=2),
                       replace(result,target_snapshots=()),replace(result,evaluation_report=forged_report)):
            ref=self.store.put("comparison",plain(forged))
            pointer.write_bytes(canonical(ref))
            with patch.object(self.provider,"snapshot",side_effect=AssertionError("No provider refresh")):
                with self.assertRaisesRegex(ValueError,"Settlement roster|Settlement evaluation"):
                    settle_prospective(self.ledger,self.provider,authorized=True)
        pointer.write_bytes(original)
        self.assertEqual(result,settle_prospective(self.ledger,self.provider,authorized=True))

    def test_historical_alias_future_data_and_late_prediction_fail_closed(self):
        self.ledger.register(authorized=True)
        close=ORIGINS[0]
        self.now=close+timedelta(minutes=1)
        self.capture(START,close+EPS,((CLOSES[0],100),(close,110)))
        original=self.provider.snapshot
        class Historical:
            def snapshot(self,query):
                result=original(query)
                return replace(result,metadata=replace(result.metadata,availability_policy="assumed_history"))
        with self.assertRaisesRegex(ValueError,"historical cache"):
            self.ledger.issue(close,Historical(),self.registry,authorized=True)
        class FutureProvider:
            def snapshot(self,query):
                result=original(query)
                return replace(result,observations=(*result.observations,
                    replace(result.observations[-1],observed_at=CLOSES[2],available_at=CLOSES[2])))
        with self.assertRaises(ValueError):
            self.ledger.issue(close,FutureProvider(),self.registry,authorized=True)
        from finthesis.components.models.baselines import Persistence
        from finthesis.engine.training.handlers import reference_component
        outer=self
        class Slow(Persistence):
            def predict(self,state,context):
                outer.now=close+timedelta(minutes=11)
                return super().predict(state,context)
        def resolver(ref):
            return Slow() if ref.kind=="model" else reference_component(ref)
        with self.assertRaisesRegex(ValueError,"too late"):
            self.ledger.issue(close,self.provider,self.registry,authorized=True,resolver=resolver)
        self.assertIsNone(self.ledger.receipt(close))
        with self.assertRaisesRegex(ValueError,"window"):
            self.ledger.issue(close,self.provider,self.registry,authorized=True)

    def test_late_registration_and_explicit_auth(self):
        with self.assertRaisesRegex(ValueError,"authorization"):
            self.ledger.register(authorized=False)
        self.now=ORIGINS[0]
        with self.assertRaisesRegex(ValueError,"after the first"):
            self.ledger.register(authorized=True)

if __name__=="__main__":
    unittest.main()

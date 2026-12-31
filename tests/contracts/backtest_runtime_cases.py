"""Actual local executor replay/accounting metrics parity with synthetic QQQ."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.qqq_sma.run import generate_fixture, make_policy, make_spec, _csv, run_reference, ASSET, CALENDAR, SOURCE_REVISION, DELAY
from finthesis.components.datasets.local import FileBars, SessionCalendar
from finthesis.core.catalog import builtin_registry
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.backtest.handlers import BacktestHandlers, resolve_replay_snapshots, persist_replay_binding
from finthesis.engine.backtest.metrics import valuation_sessions
from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
from finthesis.engine.runtime.planner import BacktestPolicy, compile_plan


class BacktestRuntimeTests(unittest.TestCase):
    def test_qqq_exact_direct_parity_and_reuse(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            fixture=generate_fixture()
            p=make_policy(fixture)
            calendar=SessionCalendar(CALENDAR,fixture.sessions[0].open_at,fixture.sessions[-1].close_at+DELAY+timedelta(seconds=1),
                                     tuple(s.close_at for s in fixture.sessions),DELAY)
            batch=make_spec(p,calendar)
            spec=batch.plan.experiments[0]
            direct=run_reference(root/"reference").candidate
            provider=FileBars(root/"reference"/"bars.csv",source_revision=SOURCE_REVISION,license="MIT",
                             volume_unit="synthetic shares",price_unit="USD/share",calendar=calendar)
            store=ArtifactStore(root/"artifacts")
            complete=valuation_sessions(p.replay)
            opens=store.put("open_quotes",tuple(q for q in fixture.opens if q.at in {s.open_at for s in complete}))
            marks=store.put("close_marks",tuple(q for q in fixture.marks if q.at in {s.close_at for s in complete}))
            policy=BacktestPolicy(p.replay,p.accounting,p.annualization,opens.digest,marks.digest)
            plan=compile_plan(spec,builtin_registry(),backtest_policies={"root":policy})
            snaps=resolve_replay_snapshots(provider,policy,plan.spec)
            binding=persist_replay_binding(store,plan,"root",snaps)
            resolved={"dataset:root.bind-data":store.artifact_value(binding),
                      f"external:open_quotes:{opens.digest}":store.artifact_value(opens),
                      f"external:close_marks:{marks.digest}":store.artifact_value(marks)}
            handlers=BacktestHandlers(store)
            executor=LocalExecutor(LocalRunStore(root/"runtime"),builtin_registry(),handlers.handlers(),code_sha256="a"*64)
            with patch.object(provider,"snapshot",side_effect=AssertionError("runtime refetch")):
                result=executor.submit(plan,resolved)
            self.assertEqual(result.record.status,"succeeded",result.record)
            store.publish_run(plan,result.record)
            metric_ref=store.resolve("metrics",result.outputs[("root.portfolio-metrics","result")].digest)
            evidence=store.read_record(metric_ref)
            metrics={row.name:row.value for row in evidence.metrics}
            for name,value in direct.report.metrics.items():
                self.assertEqual(metrics[name],value,name)
            ledger=store.read_record(store.resolve("equity_ledger",result.outputs[("root.simulate-accounting","result")].digest))
            self.assertEqual([row.equity for row in ledger.records],[float(row.equity) for row in direct.accounting.ledger])
            self.assertEqual(len(ledger.accounting_payload["fills"]),len(direct.accounting.fills))
            duplicate=executor.submit(plan,resolved)
            self.assertTrue(duplicate.reused)
            self.assertEqual(duplicate.record,result.record)

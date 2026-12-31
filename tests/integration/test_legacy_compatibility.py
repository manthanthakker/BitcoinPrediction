"""Golden, local-only contracts exercised through the legacy CLI and API."""

from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd

from btc_forecast.api import create_app
from btc_forecast.data import read_cache, validate_ohlcv

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
REPOSITORY = FIXTURES.parents[1]


class SyntheticFixtureTests(unittest.TestCase):
    def test_crypto_fixture_contains_all_utc_days_and_known_prices(self):
        frame = read_cache(FIXTURES / "synthetic_crypto_daily.csv")
        self.assertEqual(len(frame), 85)
        self.assertEqual(frame.index[0], pd.Timestamp("2024-01-01", tz="UTC"))
        self.assertEqual(frame.index[-1], pd.Timestamp("2024-03-25", tz="UTC"))
        self.assertIn(pd.Timestamp("2024-02-29", tz="UTC"), frame.index)
        self.assertTrue((frame.index.diff()[1:] == pd.Timedelta(days=1)).all())
        self.assertEqual(frame.Close.tolist(), list(range(100, 185)))
        self.assertEqual(frame.Open.tolist(), list(range(99, 184)))

    def test_exchange_calendar_gaps_missing_values_and_actions_remain_distinct(self):
        calendar = pd.read_csv(FIXTURES / "synthetic_equity_calendar.csv")
        bars = pd.read_csv(FIXTURES / "synthetic_equity_bars.csv")
        actions = pd.read_csv(FIXTURES / "synthetic_equity_actions.csv")
        expected_sessions = set(calendar.SessionDate)
        observed_sessions = set(bars.SessionDate)
        self.assertTrue(calendar.ExpectedObservation.all())
        self.assertEqual(expected_sessions - observed_sessions, {"2024-01-17"})
        self.assertFalse(
            {"2024-01-13", "2024-01-14", "2024-01-15"} & expected_sessions
        )
        self.assertTrue(observed_sessions <= expected_sessions)
        self.assertEqual(bars.loc[bars.Volume.isna(), "SessionDate"].tolist(), ["2024-01-22"])

        joined = bars.merge(calendar, on="SessionDate", validate="one_to_one")
        close = pd.to_datetime(joined.CloseUTC, utc=True)
        available = pd.to_datetime(joined.AvailableAtUTC, utc=True)
        self.assertTrue(((available - close) == pd.Timedelta(minutes=1)).all())
        self.assertEqual(
            actions.set_index("Action")["Value"].to_dict(),
            {"split_ratio": 2, "cash_dividend_per_share": 1},
        )
        action_sessions = actions.merge(calendar, on="SessionDate", validate="many_to_one")
        self.assertTrue(
            (
                pd.to_datetime(action_sessions.AvailableAtUTC, utc=True)
                < pd.to_datetime(action_sessions.OpenUTC, utc=True)
            ).all()
        )
        raw = bars.set_index("SessionDate")
        # Raw price discontinuity: the split doubles shares, not wealth.
        self.assertEqual(raw.loc["2024-01-18", "Open"] * 2, raw.loc["2024-01-16", "Close"])
        # The dividend offsets the ex-dividend change in the synthetic price.
        self.assertEqual(raw.loc["2024-01-19", "Close"] + 1, raw.loc["2024-01-18", "Close"])

        # The BTC loader must not quietly accept exchange-session data.
        with self.assertRaisesRegex(ValueError, "Missing daily bars"):
            validate_ohlcv(raw.dropna(subset=["Volume"]))


class LegacyCompatibilityTests(unittest.TestCase):
    def test_offline_cli_and_read_only_api_golden_contract(self):
        """Capture exact legacy semantics rather than just command exit codes."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            guard = root / "guard"
            guard.mkdir()
            # Python-level outbound connect/DNS audit guard for actual -m CLI.
            # This is a regression tripwire, not a security sandbox.
            (guard / "sitecustomize.py").write_text(
                "import sys\n"
                "def deny_network(event, args):\n"
                "    if event in {'socket.connect', 'socket.getaddrinfo', "
                "'socket.gethostbyname', 'socket.gethostbyname_ex'}:\n"
                "        raise RuntimeError('offline regression: network attempted')\n"
                "sys.addaudithook(deny_network)\n",
                encoding="utf-8",
            )
            home = root / "home"
            home.mkdir()
            # Keep only platform/runtime variables; omit provider tokens/keys.
            env = {
                key: os.environ[key]
                for key in ("PATH", "SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH", "LANG")
                if key in os.environ
            }
            env.update(
                HOME=str(home),
                USERPROFILE=str(home),
                PYTHONPATH=str(guard),
                PYTHONHASHSEED="42",
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )

            def python(*args, check=True):
                return subprocess.run(
                    [sys.executable, "-B", *args],
                    cwd=REPOSITORY,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=check,
                    timeout=60,
                )

            # Prove the child guard really runs, without issuing a network call.
            probe = python("-c", "import sys; sys.audit('socket.connect', None, None)", check=False)
            self.assertNotEqual(probe.returncode, 0)
            self.assertIn("offline regression: network attempted", probe.stderr)

            def cli(*args):
                return python("-m", "btc_forecast", *args)

            fixture = str(FIXTURES / "synthetic_crypto_daily.csv")
            out = root / "artifacts"
            # The legacy API reports unavailable before a forecast is published.
            # ASGI TestClient is in-process (not a real HTTP network connection).
            with ExitStack() as guards:
                for method in ("connect", "connect_ex"):
                    guards.enter_context(
                        patch.object(socket.socket, method, side_effect=AssertionError("network attempted"))
                    )
                guards.enter_context(
                    patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS attempted"))
                )
                client = guards.enter_context(TestClient(create_app(out)))
                self.assertEqual(client.get("/health").status_code, 503)
                self.assertEqual(
                    client.get("/health").json(),
                    {"detail": "Forecast artifact unavailable; run the offline forecast command"},
                )

                validated = cli("validate", "--cache", fixture)
                self.assertIn("Validated 85 daily bars", validated.stdout)
                self.assertIn("2024-01-01", validated.stdout)
                self.assertIn("2024-03-25", validated.stdout)
                cli(
                    "backtest", "--cache", fixture, "--out", str(out),
                    "--models", "persistence", "--min-train", "60", "--max-origins", "20",
                )
                predictions = pd.read_csv(out / "predictions.csv")
                self.assertEqual(
                    list(predictions.columns),
                    ["model", "model_version", "origin", "target_date", "origin_close",
                     "actual_open", "actual", "forecast", "train_bars"],
                )
                self.assertEqual(predictions.model.tolist(), ["persistence"] * 20)
                self.assertEqual(predictions.model_version.tolist(), ["persistence-v1"] * 20)
                self.assertEqual(predictions.train_bars.tolist(), list(range(65, 85)))
                self.assertEqual(predictions.origin_close.tolist(), list(range(164, 184)))
                self.assertEqual(predictions.forecast.tolist(), list(range(164, 184)))
                self.assertEqual(predictions.actual.tolist(), list(range(165, 185)))
                self.assertEqual(predictions.actual_open.tolist(), list(range(164, 184)))
                pd.testing.assert_index_equal(
                    pd.DatetimeIndex(pd.to_datetime(predictions.origin, utc=True)),
                    pd.date_range("2024-03-05", periods=20, tz="UTC", name="origin"),
                )
                pd.testing.assert_index_equal(
                    pd.DatetimeIndex(pd.to_datetime(predictions.target_date, utc=True)),
                    pd.date_range("2024-03-06", periods=20, tz="UTC", name="target_date"),
                )
                metrics = pd.read_csv(out / "metrics.csv")
                self.assertEqual(
                    metrics.to_dict(orient="records"),
                    [{"model": "persistence", "count": 20, "mae_usd": 1.0,
                      "rmse_usd": 1.0, "directional_accuracy": 0.0}],
                )

                forecasted = cli(
                    "forecast", "--cache", fixture, "--out", str(out), "--models", "persistence",
                )
                self.assertIn("Published 1 forecasts", forecasted.stdout)
                artifact = json.loads((out / "forecast.json").read_text(encoding="utf-8"))
                self.assertEqual(artifact["notice"], "Research only; not financial advice")
                record, = artifact["forecasts"]
                generated_at = datetime.fromisoformat(record["generated_at"])
                self.assertEqual(generated_at.utcoffset(), timezone.utc.utcoffset(None))
                # generated_at is intentionally nondeterministic; all other
                # baseline fields are expected to remain stable.
                self.assertEqual(
                    {key: value for key, value in record.items() if key != "generated_at"},
                    {
                        "model": "persistence", "model_version": "persistence-v1",
                        "origin": "2024-03-25T00:00:00+00:00",
                        "target_date": "2024-03-26T00:00:00+00:00",
                        "forecast_usd": 184.0, "lower_usd": 183.0, "upper_usd": 185.0,
                        "nominal_level": 0.9, "calibration_count": 20,
                        "uncertainty_method": "Empirical absolute walk-forward errors; not guaranteed coverage",
                    },
                )
                self.assertEqual(client.get("/health").json(), {"status": "ready", "research_only": True})
                self.assertEqual(client.get("/forecasts").json(), artifact)
                response = client.get("/forecast/persistence")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), record)
                self.assertEqual(client.get("/forecast/not-a-model").status_code, 404)

                cli(
                    "paper", "--out", str(out), "--model", "persistence",
                    "--starting-cash", "10000", "--fee-bps", "0", "--slippage-bps", "0",
                )
                paper = json.loads((out / "paper_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(paper["paper_transactions"], 0)
                self.assertEqual(paper["strategy_return"], 0)
                self.assertEqual(paper["strategy_max_daily_drawdown"], 0)
                self.assertAlmostEqual(paper["buy_hold_return"], 184 / 164 - 1, places=12)
                curve = pd.read_csv(out / "paper_curve.csv")
                self.assertEqual(len(curve), 20)
                self.assertFalse(curve.long.any())
                self.assertEqual(curve.strategy_equity.tolist(), [10000.0] * 20)


if __name__ == "__main__":
    unittest.main()

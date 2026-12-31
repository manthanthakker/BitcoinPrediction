"""# Optional market-data adapter: captured Alpaca daily bars

The adapter is code-only. No provider connection, credentials, download, subscription,
or redistribution is required for installation or the synthetic tests. The default
catalog remains offline. This optional dataset descriptor advertises offline
snapshot consumption; its explicit-network-capture capability is separate. Explicitly register `ALPACA_CAPTURED_BARS` from
`finthesis.core.catalog` if you want metadata discovery. The credential-bearing
capture call is deliberately separate from ordinary `DatasetProvider.snapshot()`;
an agent requesting a historical run cannot implicitly trigger a network fetch.

## Rights, price methodology and availability

- Review your own market-data entitlement, subscriber agreement and permission
  to retain data locally before setting `rights_confirmed=True`. The adapter
  does not grant data rights. The upstream provider's
  [redistribution policy](https://alpaca.markets/support/redistribute-alpaca-api)
  and [terms](https://files.alpaca.markets/disclosures/library/TermsAndConditions.pdf)
  restrict redistribution/commercial use. Use only an authorized private local
  cache (outside the checkout, private POSIX directories); do not commit data, derived artifacts exposing
  vendor data, credentials or publish it to a dashboard or LLM/service without
  the necessary permission. The adapter's MIT code license is separate from
  `LicenseRef-Alpaca-Restricted` data. An opaque account namespace is for
  separation, not authentication or entitlement verification.
- [Alpaca v2 historical stock bars](https://docs.alpaca.markets/us/reference/stockbars)
  documents pagination, available feeds, raw/split/dividend adjustments and
  symbol mapping. This version explicitly requires `feed=iex` or `feed=sip`,
  `adjustment=raw`, and `asof=-` (disable symbol mapping, **not** a vintage
  query). IEX is single-exchange, SIP consolidated, access depends on plan.
  No automatic switching, synthetic missing values, split or dividend adjustment.
  Raw price-only observations do not validate total-return performance; a
  complete separately licensed corporate action dataset and accounting
  policy are required for that. No corporate action API implemented; this adapter
  rejects all other action policies. Do not interpret raw discontinuities as
  investment returns.
- [Bar aggregation FAQ](https://docs.alpaca.markets/us/docs/market-data-faq)
  explains timestamps are left edges in New York time and trade conditions
  may affect price and volume differently. Daily observations are therefore
  labeled at the **next NY midnight** (end of civil-day interval), including
  DST and potentially extended-hours volume. An explicit NY civil-day-end
  calendar and its complete coverage are required. It is not an exchange
  regular-session close or an executable fill price. The caller supplies
  expected session days, including holidays and special sessions. Missing or
  duplicate vendor data or timestamp disagreement fails closed.
- A download made now does not establish what a trader knew ten years ago.
  Entire capture receives a conservative local receipt timestamp after all
  pages finish. Every bar's `available_at` is this timestamp. Historical
  cutoffs before the first matching actual capture fail. A corrected download
  is retained as a new content-addressed local vintage, not retroactively
  injected. Cache lookup uses exact asset/date/calendar/feed scope, picks the
  latest capture at or before cutoff, checks its digest, and rejects conflicting
  captures or corruption. This is trusted local receipt-time evidence, not a
  signed provider revision ledger or exchange timestamp.
- Transport uses Python stdlib HTTPS, a fixed market-data endpoint, no redirects,
  bounded request timeout/pagination, and sanitized transport errors. It never
  accesses trading endpoints. No SDK dependency. It does not retry
  authorization/rate-limit failures automatically; retry manually only under
  vendor limits.

## API

A caller's trusted runtime supplies explicit credentials (for example from its
own secret store or environment) only to the capture call. Do not put
credentials inside a spec, cache, log or agent prompt.

```python
import os
from finthesis.components.datasets.local import SessionCalendar
from finthesis.components.datasets.market_provider import AlpacaCapturedBars, CALENDAR

# 'start', 'end' and 'expected_day_ends' are caller-supplied aware datetimes;
# all expected_day_ends are NY midnight ending a completed vendor bar day.
calendar = SessionCalendar(CALENDAR, start, end, tuple(expected_day_ends))
provider = AlpacaCapturedBars(
    cache_dir="/your/private/local/cache", account_namespace="my-account",
    calendar=calendar, feed="iex", rights_confirmed=True, network_enabled=True,
)
# Explicit opt-in network capture. Not executed by the tests:
snapshot = provider.capture(
    assets=("QQQ",), start=start, end=end,
    key_id=os.environ["APCA_API_KEY_ID"],
    secret_key=os.environ["APCA_API_SECRET_KEY"],
)
# The returned cutoff is actual capture time. snapshot() performs no network.
assert provider.snapshot(snapshot.request) == snapshot
```

Offline verification:
`python -m unittest tests.test_finthesis_market_provider -v`. All records are
synthetic mocked pages; no real market-data smoke has been run or authorized.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from contextlib import contextmanager
import stat
from uuid import uuid4
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

from ...core.contracts import ComponentManifest, DataRequest, Observation
from .local import FIELDS, LocalBars, SessionCalendar, instant

ID = "finthesis/alpaca-captured-bars"
LICENSE = "LicenseRef-Alpaca-Restricted"
CALENDAR = "alpaca_ny_day_end"
MANIFEST = ComponentManifest(ID, "dataset", "0.1.0",
    "Locally captured Alpaca raw daily bars, not historical vintages", "MIT",
    ("snapshot", "ohlcv", "explicit-network-capture"), network_required=False)
_NY = ZoneInfo("America/New_York")
_URL = "https://data.alpaca.markets/v2/stocks/bars"
_MAX_BYTES = 16 * 1024 * 1024
_SYMBOL = re.compile(r"[A-Z][A-Z0-9.]{0,15}", re.ASCII)
_NAMESPACE = re.compile(r"[A-Za-z0-9_-]{1,64}", re.ASCII)
_PROVIDER_FIELDS = dict(zip(FIELDS, ("o", "h", "l", "c", "v")))


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


class NoCapturedVintageError(ValueError):
    """No eligible receipt-time vintage for this exact request."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _get(params: Mapping[str, str], headers: Mapping[str, str], timeout: float) -> dict:
    """Fixed TLS market-data host only; never redirect credentials or log payloads."""
    try:
        request = Request(_URL + "?" + urlencode(params), headers=dict(headers))
        with build_opener(_NoRedirect(), HTTPSHandler()).open(request, timeout=timeout) as response:
            raw = response.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("Provider response exceeds configured limit")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Expected provider object")
        return result
    except HTTPError as error:
        raise RuntimeError(f"Market data request failed (HTTP {error.code})") from None
    except (URLError, TimeoutError, OSError, ValueError):
        raise RuntimeError("Market data request or response failed") from None


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AlpacaCapturedBars:
    """Private exact-scope cache. Capture explicitly, then snapshot offline.

    Daily vendor bars cover a New York civil day, not necessarily just the
    primary exchange session. Each observation is stamped at the *end* of that
    civil day and is never available before the entire response is received.
    Capture uses raw prices only; corporate-action-adjusted or total-return
    requests are rejected. No trades, account queries or implicit credentials.
    """

    manifest = MANIFEST

    def __init__(self, *, cache_dir: str | Path, account_namespace: str,
                 calendar: SessionCalendar, feed: str,
                 rights_confirmed: bool = False, network_enabled: bool = False,
                 corporate_action_policy: str = "raw_price_only",
                 timeout_seconds: float = 10, max_pages: int = 100,
                 transport: Callable = _get, clock: Callable = _now):
        if rights_confirmed is not True:
            raise ValueError("Confirm applicable data access and local storage rights")
        if type(network_enabled) is not bool or feed not in ("iex", "sip"):
            raise ValueError("Explicit IEX or SIP feed and boolean network setting required")
        if not _NAMESPACE.fullmatch(account_namespace):
            raise ValueError("Use an opaque nonsecret account namespace")
        if (calendar.id != CALENDAR or calendar.delivery_delay != timedelta(0)
                or any(x.astimezone(_NY).time() != datetime.min.time() for x in calendar.closes)):
            raise ValueError("Expected explicit New York civil-day-end calendar, not regular-session closes")
        if corporate_action_policy != "raw_price_only":
            raise ValueError("Corporate-action or total-return adjustment not supported")
        if not 0 < timeout_seconds <= 60 or type(timeout_seconds) is bool:
            raise ValueError("Timeout must be within (0,60] seconds")
        if type(max_pages) is not int or not 1 <= max_pages <= 1000:
            raise ValueError("Invalid pagination bound")
        self.folder = Path(cache_dir) / account_namespace
        self.calendar, self.feed = calendar, feed
        self.network_enabled, self.timeout, self.max_pages = network_enabled, timeout_seconds, max_pages
        self.transport, self.clock = transport, clock

    def _scope(self, request):
        assets = tuple(sorted(request.assets))
        if not assets or len(set(assets)) != len(assets) or any(not _SYMBOL.fullmatch(x) for x in assets):
            raise ValueError("Unique canonical US stock symbols required")
        if request.calendar != CALENDAR or not self.calendar.start <= request.start < request.end <= self.calendar.end:
            raise ValueError("Calendar mismatch or missing explicit calendar coverage")
        closes = tuple(x for x in self.calendar.closes if request.start <= x < request.end)
        if not closes:
            raise ValueError("No declared complete civil-day bars in request")
        scope = {"schema": 1, "feed": self.feed, "adjustment": "raw", "asof": "-",
                 "calendar": CALENDAR, "assets": list(assets), "start": request.start.isoformat(),
                 "end": request.end.isoformat(), "closes": [x.isoformat() for x in closes]}
        return assets, closes, scope

    def capture(self, *, assets: tuple[str, ...], start: datetime, end: datetime,
                key_id: str, secret_key: str):
        """Capture current responses for a fixed completed interval with explicit credentials.

        There is deliberately no as_of input: capture is an observed receipt,
        not an on-demand service for historical vintages. Use the returned
        snapshot's request.as_of as the earliest valid read cutoff.
        """
        if not self.network_enabled:
            raise ValueError("Network capture is disabled")
        if not all(isinstance(x, str) and x.strip() and "\n" not in x and "\r" not in x
                   for x in (key_id, secret_key)):
            raise ValueError("Explicit provider credentials required")
        started = instant(self.clock())
        request = DataRequest(assets, start, end, started, CALENDAR)
        assets, closes, scope = self._scope(request)
        if request.end > started or any(x >= started for x in closes):
            raise ValueError("Capture requires completed intervals and a current cutoff; no historical backfill")
        starts = {instant(datetime.combine(x.astimezone(_NY).date() - timedelta(days=1),
                                            datetime.min.time(), _NY)): x for x in closes}
        params = {"symbols": ",".join(assets), "timeframe": "1Day",
                  "start": min(starts).isoformat(), "end": (max(closes) - timedelta(microseconds=1)).isoformat(),
                  "adjustment": "raw", "feed": self.feed, "asof": "-", "sort": "asc", "limit": "10000"}
        headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret_key}
        collected = {}
        tokens = set()
        for _ in range(self.max_pages):
            try:
                page = self.transport(dict(params), headers, self.timeout)
            except Exception:
                # Arbitrary transport exception strings may include credentials.
                raise RuntimeError("Market data capture failed; no cache written") from None
            bars = page.get("bars") if isinstance(page, dict) else None
            if not isinstance(bars, dict) or not set(bars) <= set(assets):
                raise ValueError("Invalid provider symbol coverage")
            for asset, values in bars.items():
                if not isinstance(values, list):
                    raise ValueError("Invalid bar list")
                for raw in values:
                    try:
                        close = starts[instant(raw["t"])]
                        values = {f: raw[k] for f, k in _PROVIDER_FIELDS.items()}
                    except (KeyError, TypeError, ValueError):
                        raise ValueError("Unexpected or invalid provider timestamp/bar") from None
                    if (asset, close) in collected:
                        raise ValueError("Duplicate provider bar")
                    collected[asset, close] = values
            token = page.get("next_page_token")
            if token is None:
                break
            if not isinstance(token, str) or not token or token in tokens:
                raise ValueError("Invalid/repeated provider pagination token")
            tokens.add(token)
            params["page_token"] = token
        else:
            raise ValueError("Provider pagination bound exhausted")
        received = instant(self.clock())
        if received < started:
            raise ValueError("Capture clock moved backward")
        if set(collected) != {(a, c) for a in assets for c in closes}:
            raise ValueError("Missing expected provider bar")
        payload = {"scope": scope, "captured_at": received.isoformat(),
                   "rows": [{"asset": a, "close": c.isoformat(), "values": values}
                            for (a, c), values in sorted(collected.items())]}
        result = self._snapshot(payload, DataRequest(assets, request.start, request.end, received, CALENDAR))
        self._save(payload)
        return result

    def _snapshot(self, payload, request):
        captured = instant(payload["captured_at"])
        if captured > request.as_of:
            raise NoCapturedVintageError("No captured vintage at requested cutoff")
        assets, closes, scope = self._scope(request)
        if payload["scope"] != scope or any(close >= captured for close in closes):
            raise ValueError("Invalid capture scope or chronology")
        rows = [Observation(r["asset"], instant(r["close"]), captured, r["values"])
                for r in payload["rows"]]
        if len(rows) != len(assets)*len(closes) or {
            (r.asset,r.observed_at) for r in rows
        } != {(a,c) for a in assets for c in closes}:
            raise ValueError("Invalid capture row coverage")
        digest = _sha(payload)
        return LocalBars(rows, source_revision=f"capture:{digest}", source_sha256=digest,
                         license=LICENSE, price_unit="USD", volume_unit="shares",
                         calendar=self.calendar, provider_id=ID,
                         availability_policy="receipt_time_only_no_historical_vintage_or_corporate_actions"
                         ).snapshot(request)

    @contextmanager
    def _scope_folder(self, scope, *, create):
        """Open a POSIX private directory without following any symlink component."""
        folder = self.folder / _sha(scope)
        if ".." in folder.parts:
            raise ValueError("Unsafe parent traversal in cache path")
        if (not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY")
                or os.open not in os.supports_dir_fd):
            raise RuntimeError("Private capture cache requires POSIX directory handles")
        folder = folder.absolute()
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(folder.anchor, flags)
        try:
            for index, part in enumerate(folder.parts[1:],1):
                try:
                    child = os.open(part, flags, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=fd)
                        os.fsync(fd)
                    except FileExistsError:
                        pass
                    child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
                # The explicit cache root, account namespace and scope directory
                # must be private and owned by this principal. Public ancestors
                # (e.g. /tmp) are allowed, but no symlink is traversed.
                if index >= len(folder.parts)-3:
                    info = os.fstat(fd)
                    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
                        raise ValueError("Cache directories must be owned and private (0700)")
            yield fd
        except FileNotFoundError:
            raise
        except OSError:
            raise ValueError("Unsafe or inaccessible market-data cache path") from None
        finally:
            os.close(fd)

    @staticmethod
    def _read_entry(fd, name):
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            entry = os.open(name, flags, dir_fd=fd)
            with os.fdopen(entry, "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) & 0o077):
                    raise ValueError("Unsafe cache file permissions or type")
                return stream.read()
        except OSError:
            raise ValueError("Unsafe or inaccessible cache file") from None

    def _save(self, payload):
        encoded = _canonical(payload)
        path = _sha(payload) + ".json"
        with self._scope_folder(payload["scope"], create=True) as fd:
            name = ".tmp-" + uuid4().hex
            tmp = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                          mode=0o600, dir_fd=fd)
            try:
                with os.fdopen(tmp, "wb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(name, path, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                except FileExistsError:
                    if self._read_entry(fd,path) != encoded:
                        raise ValueError("Existing cache digest collision or corruption")
                os.fsync(fd)
            finally:
                os.unlink(name, dir_fd=fd)
                os.fsync(fd)

    def snapshot(self, request: DataRequest):
        """Read the newest eligible *previously captured* exact-scope vintage."""
        assets, _, scope = self._scope(request)
        if request.as_of > instant(self.clock()):
            raise ValueError("Future cutoff unsupported")
        candidates = []
        try:
            with self._scope_folder(scope, create=False) as fd:
                for name in os.listdir(fd):
                    if not name.endswith(".json"):
                        continue
                    try:
                        payload = json.loads(self._read_entry(fd,name))
                        if (set(payload) != {"scope","captured_at","rows"}
                                or name != _sha(payload)+".json" or payload["scope"] != scope):
                            raise ValueError
                        captured = instant(payload["captured_at"])
                    except (ValueError, OSError, TypeError, KeyError):
                        raise ValueError("Corrupt or unsafe cached vintage") from None
                    if captured <= request.as_of:
                        candidates.append((captured, name, payload))
        except FileNotFoundError:
            pass
        if not candidates:
            raise NoCapturedVintageError("No captured vintage at requested cutoff")
        latest = max(x[0] for x in candidates)
        winners = [x for x in candidates if x[0] == latest]
        if len(winners) != 1:
            raise ValueError("Conflicting captures at the same receipt time")
        return self._snapshot(winners[0][2], DataRequest(assets, request.start, request.end,
                                                        request.as_of, CALENDAR))

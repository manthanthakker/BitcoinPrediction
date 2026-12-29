"""Opt-in, private research downloads; never used implicitly by forecasting."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlencode
from urllib.request import urlopen
import zipfile

import numpy as np
import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_TERMS = "https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html"
FRED_TERMS = "https://fred.stlouisfed.org/legal/terms/"
BINANCE = "https://data.binance.vision/data/futures/um"
BINANCE_TERMS = "https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md"
CM = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
CM_TERMS = "https://github.com/coinmetrics/data#license"
MAX_BYTES = 24 * 1024 * 1024
DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Source:
    provider: str
    identifier: str
    url: str
    terms: str
    license_note: str
    calendar: str
    publication_note: str
    fields: tuple[str, ...]


SOURCES = {}
for symbol in ("BTC-USD", "ETH-USD", "SOL-USD", "SPY", "QQQ", "GC=F", "DX-Y.NYB", "^VIX"):
    SOURCES["yahoo:" + symbol] = Source(
        "yahoo", symbol, "https://finance.yahoo.com/quote/" + symbol + "/history/",
        YAHOO_TERMS, "Personal research only; third-party rights may apply",
        "daily" if symbol.endswith("-USD") else "sessions",
        "Provider daily session date (not UTC publication); final close only; no historical availability guarantee",
        ("open", "high", "low", "close", "volume"))
for series in ("DGS10", "DTWEXBGS", "VIXCLS"):
    SOURCES["fred:" + series] = Source(
        "fred", series, FRED, FRED_TERMS,
        "FRED personal use; series-level terms apply; VIXCLS is third-party copyrighted",
        "sessions", "Observation date, not release date; revisions and release lags possible; not vintage data",
        ("value",))
for name, fields, note in (
    ("funding", ("funding_rate",), "Monthly ZIP, funding event timestamps UTC; archive available after month-end"),
    ("open_interest", ("open_interest", "open_interest_value"), "Daily metrics ZIP; use last UTC observation per day; archive published later"),
    ("basis", ("mark_close", "index_close", "basis_ratio"), "Daily mark/index close ZIPs; UTC completed day, archive published later"),
):
    SOURCES["binance:" + name] = Source(
        "binance", "BTCUSDT:" + name, BINANCE, BINANCE_TERMS,
        "CC BY-NC-SA 4.0 plus Vision terms; private noncommercial research",
        "daily" if name != "funding" else "events", note, fields)
SOURCES["coinmetrics:btc"] = Source(
    "coinmetrics", "btc", CM, CM_TERMS, "CC BY-NC 4.0", "daily",
    "UTC observation date; daily archive, publication lag/revisions possible; not vintage data",
    ("AdrActCnt", "TxCnt", "SplyCur", "CapMrktCurUSD", "CapMVRVCur"))


def dates(start, end):
    a, b = pd.Timestamp(date.fromisoformat(start), tz="UTC"), pd.Timestamp(date.fromisoformat(end), tz="UTC")
    if a >= b or b > pd.Timestamp.now(tz="UTC").normalize():
        raise ValueError("Require nonempty [start,end) of completed UTC dates")
    if b - a > pd.Timedelta(days=366 * 20):
        raise ValueError("Request at most 20 years per invocation")
    return a, b


def bounded_read(url):
    with urlopen(url, timeout=20) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Provider response exceeds safety limit")
    return raw


def csv_zip(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        files = archive.infolist()
        if len(files) != 1 or files[0].file_size > MAX_BYTES:
            raise ValueError("Unexpected or oversized archive")
        return archive.read(files[0])


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def validate(frame, source, a, b, allow_gaps=False):
    frame = frame.copy()
    if tuple(frame.columns) != source.fields:
        raise ValueError(f"Unexpected schema: {list(frame.columns)}")
    frame.index = pd.to_datetime(frame.index, utc=True, errors="raise", format="mixed")
    if frame.index.has_duplicates or frame.index.isna().any():
        raise ValueError("Invalid/duplicate timestamps")
    frame = frame.sort_index()
    frame = frame[(frame.index >= a) & (frame.index < b)]
    if frame.empty:
        raise ValueError("No observations in requested span")
    frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing or non-finite observation")
    if source.calendar != "events" and not (frame.index == frame.index.normalize()).all():
        raise ValueError("Expected date labels at UTC midnight")
    present = frame.index.normalize().unique()
    expected = pd.date_range(a, b - DAY, freq="D")
    if source.calendar == "sessions":
        expected = expected[expected.dayofweek < 5]
    missing = expected.difference(present)
    if len(missing) and not (source.calendar == "sessions" and allow_gaps):
        raise ValueError("Missing coverage: " + ", ".join(t.date().isoformat() for t in missing[:10]))
    if source.calendar == "events" and (frame.index.to_series().diff().dropna() > pd.Timedelta(hours=24)).any():
        raise ValueError("Funding event gap exceeds one day")
    if "open_interest" in frame and (frame < 0).any().any():
        raise ValueError("Negative open interest")
    if "close" in frame:
        prices = frame[["open", "high", "low", "close"]]
        if (prices <= 0).any().any() or (frame.volume < 0).any():
            raise ValueError("Nonpositive price/negative volume")
        if (frame.high < prices.max(axis=1)).any() or (frame.low > prices.min(axis=1)).any():
            raise ValueError("Invalid OHLC range")
    frame.index.name = "timestamp"
    return frame, [t.date().isoformat() for t in missing]


def download(source, a, b, read=bounded_read):
    """Return observations, exact request URLs and downloaded payloads for local hashing."""
    start, end = a.date().isoformat(), b.date().isoformat()
    raw_files = []

    def get(url, zipped=False):
        data = read(url)
        raw_files.append((url, data))
        return csv_zip(data) if zipped else data

    if source.provider == "yahoo":
        import yfinance as yf
        frame = yf.download(source.identifier, start=start, end=end, interval="1d",
                            auto_adjust=False, progress=False, threads=False, timeout=20)
        if isinstance(frame.columns, pd.MultiIndex):
            frame = frame.xs(source.identifier, axis=1, level=-1)
        frame = frame.rename(columns=str.lower)
        # Yahoo returns calendar session labels; retain those, do not shift dates by timezone.
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
        frame = frame[list(source.fields)]
        # yfinance exposes decoded observations, not the HTTP response bytes.
        raw_files.append((source.url, frame.to_csv().encode()))
    elif source.provider == "fred":
        url = FRED + "?" + urlencode({"id": source.identifier, "cosd": start,
                                      "coed": (b - DAY).date().isoformat()})
        frame = pd.read_csv(io.BytesIO(get(url)), index_col=0, na_values=["."])
        frame = frame[[source.identifier]].rename(columns={source.identifier: "value"}).dropna()
    elif source.provider == "coinmetrics":
        frame = pd.read_csv(io.BytesIO(get(source.url)), index_col="time", usecols=["time", *source.fields])
        frame = frame[list(source.fields)]
    else:
        # Small daily/monthly archives only, no account/execution API or geographic workarounds.
        name = source.identifier.split(":")[1]
        if name == "funding":
            months = pd.period_range(a.tz_localize(None), (b-DAY).tz_localize(None), freq="M")
            frames = []
            for month in months:
                url = f"{BINANCE}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{month}.zip"
                f = pd.read_csv(io.BytesIO(get(url, True)))
                f.index = pd.to_datetime(f["calc_time"], unit="ms", utc=True)
                frames.append(f[["last_funding_rate"]].rename(columns={"last_funding_rate":"funding_rate"}))
            frame = pd.concat(frames)
        else:
            if (b-a).days > 31:
                raise ValueError("Binance daily archives limited to 31 days per request")
            frames = []
            for day in pd.date_range(a, b-DAY):
                label = day.date().isoformat()
                if name == "open_interest":
                    url = f"{BINANCE}/daily/metrics/BTCUSDT/BTCUSDT-metrics-{label}.zip"
                    f = pd.read_csv(io.BytesIO(get(url, True)))
                    f.index = pd.to_datetime(f["create_time"], utc=True, format="mixed")
                    if f.index.has_duplicates or not (f.index.normalize() == day).all():
                        raise ValueError("Unexpected metrics timestamps")
                    if f.empty or (pd.to_numeric(f["sum_open_interest"], errors="raise") < 0).any():
                        raise ValueError("Invalid open interest observations")
                    row = f.sort_index().iloc[-1]
                    frames.append(pd.DataFrame({"open_interest":[row["sum_open_interest"]],
                                                "open_interest_value":[row["sum_open_interest_value"]]}, index=[day]))
                else:
                    closes = []
                    for kind in ("markPriceKlines", "indexPriceKlines"):
                        url = f"{BINANCE}/daily/{kind}/BTCUSDT/1d/BTCUSDT-1d-{label}.zip"
                        f = pd.read_csv(io.BytesIO(get(url, True)), header=None)
                        # Futures archives may include a header.
                        if str(f.iloc[0, 0]).lower() in ("open_time", "open time"):
                            f = f.iloc[1:]
                        if len(f) != 1 or pd.to_datetime(int(f.iloc[0,0]), unit="ms", utc=True) != day:
                            raise ValueError("Unexpected daily kline")
                        closes.append(float(f.iloc[0,4]))
                    mark, index = closes
                    if mark <= 0 or index <= 0:
                        raise ValueError("Invalid basis prices")
                    frames.append(pd.DataFrame({"mark_close":[mark], "index_close":[index],
                                                "basis_ratio":[mark/index - 1]}, index=[day]))
            frame = pd.concat(frames)
    return frame, raw_files


def request_partitions(source, a, b):
    """Deterministic bounded provider requests; partition at UTC year boundaries."""
    while a < b:
        year_end = pd.Timestamp(year=a.year + 1, month=1, day=1, tz="UTC")
        limit = pd.Timedelta(days=31 if source.provider == "binance" and
                            not source.identifier.endswith(":funding") else 366)
        hi = min(b, year_end, a + limit)
        yield a, hi
        a = hi


def _checked_blob(directory, item, prefix, suffix):
    digest = item["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or item["path"] != f"{prefix}/{digest}.{suffix}":
        raise ValueError("Invalid content-addressed cache path")
    raw = (directory / item["path"]).read_bytes()
    if sha(raw) != digest:
        raise ValueError("Cache checksum mismatch")
    return raw


def load_cached(key, root, start=None, end=None, *, allow_gaps=False):
    """Offline verified read of existing coverage, no provider calls."""
    directory = Path(root) / key.replace(":", "_").replace("^", "index_")
    old = json.loads((directory / "manifest.json").read_text())
    if old["source_key"] != key or old["version"] not in (1, 2):
        raise ValueError("Cache manifest source/version mismatch")
    for item in old["payloads"]:
        _checked_blob(directory, item, "raw", "bin")
    for item in old.get("partitions", []):
        _checked_blob(directory, item, "processed", "csv")
    raw = _checked_blob(directory, old["processed"], "processed", "csv")
    old_a, old_b = dates(old["requested_start"], old["requested_end_exclusive"])
    cached, _ = validate(pd.read_csv(io.BytesIO(raw), index_col="timestamp"), SOURCES[key], old_a, old_b, allow_gaps)
    a, b = dates(start or old["requested_start"], end or old["requested_end_exclusive"])
    if a < old_a or b > old_b:
        raise ValueError("Requested coverage not cached")
    frame, _ = validate(cached, SOURCES[key], a, b, allow_gaps)
    return frame, old


def sync(key, start, end, root, *, allow_gaps=False, refresh=False, fetch=download):
    source = SOURCES[key]
    a, b = dates(start, end)
    # Fixed path under gitignored cache; manifests are the atomic commit pointer.
    directory = Path(root) / key.replace(":", "_").replace("^", "index_")
    manifest_path = directory / "manifest.json"
    old = None
    old_frame = None
    if manifest_path.exists():
        old_frame, old = load_cached(key, root, allow_gaps=allow_gaps)
        old_a, old_b = dates(old["requested_start"], old["requested_end_exclusive"])
        if not refresh and old_a <= a and b <= old_b:
            validate(old_frame, source, a, b, allow_gaps)
            return old
        if not refresh and (a > old_b or b < old_a):
            raise ValueError("Disjoint extension; use --refresh or request contiguous coverage")
        if not refresh:
            spans = [(a, min(b, old_a)), (max(a, old_b), b)]
            a, b = min(a, old_a), max(b, old_b)
            if (b-a).days > 366 * 20:
                raise ValueError("Combined cache exceeds 20 year bound")
        else:
            spans = [(a,b)]
    else:
        spans = [(a,b)]
    frames = [] if old_frame is None or refresh else [old_frame]
    payloads = [] if old is None or refresh else old["payloads"]
    for lo, hi in (part for start_, end_ in spans if start_ < end_ for part in request_partitions(source,start_,end_)):
        frame, raws = fetch(source, lo, hi)
        if frame.empty and source.calendar == "sessions" and (allow_gaps or
                not any(d.dayofweek < 5 for d in pd.date_range(lo,hi-DAY))):
            valid = frame
        else:
            valid, _ = validate(frame, source, lo, hi, allow_gaps)
        if not valid.empty:
            frames.append(valid)
        when = datetime.now(timezone.utc).isoformat()
        for url, data in raws:
            digest = sha(data)
            path = f"raw/{digest}.bin"
            atomic(directory / path, data)
            payloads.append({"url":url, "path":path, "sha256":digest, "retrieved_at":when,
                             "requested_start":lo.date().isoformat(), "requested_end_exclusive":hi.date().isoformat(),
                             "representation":"decoded CSV" if source.provider == "yahoo" else "HTTP response"})
    if not frames:
        raise ValueError("No observations in requested span")
    frame, gaps = validate(pd.concat(frames), source, a, b, allow_gaps)
    data = frame.to_csv().encode()
    digest = sha(data)
    path = f"processed/{digest}.csv"
    atomic(directory / path, data)
    partitions = []
    for year, partition in frame.groupby(frame.index.year):
        block = partition.to_csv().encode()
        block_digest = sha(block)
        block_path = f"processed/{block_digest}.csv"
        atomic(directory / block_path, block)
        partitions.append({"year":int(year),"path":block_path,"sha256":block_digest,"rows":len(partition),
                           "first_timestamp":partition.index[0].isoformat(),"last_timestamp":partition.index[-1].isoformat()})
    result = {"version":2, "source_key":key, "source":{**asdict(source), "fields":list(source.fields)},
              "requested_start":a.date().isoformat(), "requested_end_exclusive":b.date().isoformat(),
              "available_start":frame.index[0].isoformat(), "available_end":frame.index[-1].isoformat(),
              "timestamp_convention":"UTC event timestamps or UTC-midnight observation/session labels, not proof of availability",
              "retrieved_at":datetime.now(timezone.utc).isoformat(), "missing_weekdays":gaps,
              "coverage_status":"session gaps require manual verification" if gaps else "complete date coverage",
              "processed":{"path":path, "sha256":digest, "rows":len(frame), "schema":["timestamp", *source.fields]},
              "payloads":payloads,"partitions":partitions}
    atomic(manifest_path, (json.dumps(result, indent=2, sort_keys=True)+"\n").encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for action in ("sync", "validate"):
        p = sub.add_parser(action)
        p.add_argument("source", choices=SOURCES)
        p.add_argument("--start", required=True)
        p.add_argument("--end", required=True, help="Exclusive UTC date")
        p.add_argument("--cache", default=".cache/external")
        p.add_argument("--allow-calendar-gaps", action="store_true",
                       help="Explicitly allow and report missing weekdays in session data; verify holidays yourself")
        if action == "sync":
            p.add_argument("--private-research", action="store_true", required=True,
                           help="Confirm authorized private noncommercial usage and provider terms")
            p.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.command == "list":
        result = {key:asdict(source) for key, source in SOURCES.items()}
    else:
        def offline(*_):
            raise ValueError("Requested coverage not cached; run sync explicitly")
        try:
            result = sync(args.source, args.start, args.end, args.cache,
                          allow_gaps=args.allow_calendar_gaps, refresh=getattr(args,"refresh",False),
                          fetch=offline if args.command == "validate" else download)
        except Exception as exc:
            parser.exit(1, f"No validated coverage: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

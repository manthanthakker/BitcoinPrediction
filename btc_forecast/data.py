"""Validated UTC daily OHLCV data and explicit local cache."""
from pathlib import Path
import os
import tempfile
import numpy as np
import pandas as pd

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def validate_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Reject gaps, duplicate timestamps, missing and invalid bars; do not impute."""
    if raw.empty or isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("Expected a non-empty single-ticker OHLCV frame")
    if not set(COLUMNS).issubset(raw.columns):
        raise ValueError("Missing required OHLCV columns")
    frame = raw[COLUMNS].copy()
    timestamps = pd.to_datetime(frame.index, utc=True, errors="raise", format="mixed")
    if timestamps.isna().any() or timestamps.has_duplicates:
        raise ValueError("Invalid or duplicate UTC timestamps")
    if not (timestamps == timestamps.normalize()).all():
        raise ValueError("Expected daily UTC-midnight bar labels")
    frame.index = timestamps
    frame.index.name = "Date"
    frame = frame.sort_index()
    expected = pd.date_range(frame.index[0], frame.index[-1], freq="D", tz="UTC")
    if not frame.index.equals(expected):
        raise ValueError("Missing daily bars; refuse silent forward filling")
    frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("OHLCV contains missing/non-finite values")
    if (frame[["Open","High","Low","Close"]] <= 0).any().any() or (frame.Volume < 0).any():
        raise ValueError("Invalid price or volume")
    if (frame.High < frame[["Open","Low","Close"]].max(axis=1)).any() or (frame.Low > frame[["Open","High","Close"]].min(axis=1)).any():
        raise ValueError("Inconsistent high/low prices")
    return frame


def read_cache(path: str | Path) -> pd.DataFrame:
    return validate_ohlcv(pd.read_csv(path, index_col="Date"))


def write_cache(frame: pd.DataFrame, path: str | Path) -> None:
    frame = validate_ohlcv(frame)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=destination.parent, prefix=".ohlcv-", suffix=".csv")
    os.close(fd)
    try:
        frame.to_csv(tmp)
        os.replace(tmp, destination)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def download_btc(start: str, end: str) -> pd.DataFrame:
    """Fetch BTC/USD daily bars for [start, end), explicitly excluding current UTC day."""
    import yfinance as yf
    start_day = pd.Timestamp(start, tz="UTC")
    end_day = min(pd.Timestamp(end, tz="UTC"), pd.Timestamp.now(tz="UTC").normalize())
    if start_day != start_day.normalize() or end_day != end_day.normalize() or start_day >= end_day:
        raise ValueError("Start and end must be UTC dates with start < end")
    raw = yf.download("BTC-USD", start=start_day.date().isoformat(),
                      end=end_day.date().isoformat(), interval="1d",
                      auto_adjust=False, progress=False, threads=False, timeout=30)
    if isinstance(raw.columns, pd.MultiIndex):
        # Modern yfinance adds a ticker level even for one ticker.
        ticker_level = next((i for i in range(raw.columns.nlevels)
                             if "BTC-USD" in raw.columns.get_level_values(i)), None)
        if ticker_level is None:
            raise ValueError("Unexpected ticker in data")
        raw = raw.xs("BTC-USD", level=ticker_level, axis=1)
    frame = validate_ohlcv(raw)
    expected = pd.date_range(start_day, end_day - pd.Timedelta(days=1), freq="D", tz="UTC")
    if not frame.index.equals(expected):
        raise ValueError("Provider returned an incomplete requested date range")
    return frame

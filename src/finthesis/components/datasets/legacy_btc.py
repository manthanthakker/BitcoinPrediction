"""Point-in-time adapter around the released BTC cache validator (no download)."""

from datetime import timedelta
from pathlib import Path
import hashlib
import io

from ...core.contracts import ComponentManifest, Observation
from .local import FIELDS, LocalBars

MANIFEST = ComponentManifest(
    id="finthesis/legacy-btc-cache", family="dataset", version="0.1.0",
    description="Validate an explicitly supplied local BTC OHLCV cache",
    license="MIT", capabilities=("snapshot", "ohlcv"), dependencies=("pandas", "numpy"),
)


class LegacyBTCBars(LocalBars):
    """Midnight labels denote the bar's start, never when its close was known.

    Legacy cache contains neither a historical publication timestamp nor a
    revision history. The supplied delay is an explicit approximation, not a
    verified point-in-time vendor archive.
    """

    def __init__(self, path: str | Path, *, source_revision: str, license: str,
                 volume_unit: str, delivery_delay: timedelta = timedelta(0)) -> None:
        import pandas as pd
        from btc_forecast.data import validate_ohlcv

        data = Path(path).read_bytes()
        frame = validate_ohlcv(pd.read_csv(io.BytesIO(data), index_col="Date"))
        rows = []
        for label, values in frame.iterrows():
            close = label.to_pydatetime() + timedelta(days=1)
            rows.append(Observation("BTC-USD", close, close + delivery_delay,
                                    {key: float(values[key.title()]) for key in FIELDS}))
        super().__init__(rows, source_revision=source_revision,
                         source_sha256=hashlib.sha256(data).hexdigest(), license=license,
                         price_unit="USD/BTC", volume_unit=volume_unit,
                         delivery_delay=delivery_delay, provider_id=MANIFEST.id,
                         availability_policy="assumed_close_plus_delay_no_revision_history")

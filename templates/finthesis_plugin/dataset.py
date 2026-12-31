"""Dataset scaffold: local, fixed, synthetic observations with provenance."""
from datetime import datetime,timedelta,timezone
from hashlib import sha256

from finthesis.components.datasets.local import LocalBars
from finthesis.core.contracts import ComponentManifest,Observation
from finthesis.core.registry import Compatibility,ComponentDescriptor

MANIFEST=ComponentManifest("template/dataset","dataset","0.1.0","Synthetic OHLCV dataset","MIT",("snapshot","ohlcv"))


class TemplateDataset(LocalBars):
    manifest=MANIFEST
    def __init__(self):
        start=datetime(2025,1,1,tzinfo=timezone.utc)
        rows=tuple(Observation("SYNTH",start+i*timedelta(days=1),start+i*timedelta(days=1),
                               {"open":100+i,"high":101+i,"low":99+i,"close":100+i,"volume":1000.})
                   for i in range(4))
        # Canonical digest of all authored rows, including timestamps; units are declared separately.
        import json
        payload=[{"asset":row.asset,"observed_at":row.observed_at.isoformat(),
                  "available_at":row.available_at.isoformat(),"values":dict(row.values)} for row in rows]
        source=sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        super().__init__(rows,source_revision="template-v1",source_sha256=source,license="MIT",
                         price_unit="synthetic price",volume_unit="synthetic units",
                         provider_id=MANIFEST.id,availability_policy="synthetic_at_bar_close")


DESCRIPTOR=ComponentDescriptor(MANIFEST,"templates.finthesis_plugin.dataset:TemplateDataset",
    compatibility=Compatibility(provided_fields=("open","high","low","close","volume"),
                                supported_assets=("SYNTH",),calendars=("utc_daily",),data_license="MIT"))

"""Illustrative dataset adapter stub; not registered or executable."""

from ...core.contracts import ComponentManifest, DataRequest, DatasetSnapshot

MANIFEST = ComponentManifest(
    id="example/dataset", family="dataset", version="0.1.0",
    description="Dataset provider interface example (stub)", license="MIT",
)


class ExampleDataset:
    def snapshot(self, request: DataRequest) -> DatasetSnapshot:
        raise NotImplementedError("Supply a concrete point-in-time data provider")

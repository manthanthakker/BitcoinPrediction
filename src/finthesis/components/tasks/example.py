"""Illustrative task adapter stub; not registered or executable."""

from ...core.contracts import ComponentManifest, TaskDefinition, TaskRequest

MANIFEST = ComponentManifest(
    id="example/task", family="task", version="0.1.0",
    description="Task interface example (stub)", license="MIT",
)


class ExampleTask:
    def define(self, request: TaskRequest) -> TaskDefinition:
        raise NotImplementedError("Supply a concrete task definition")

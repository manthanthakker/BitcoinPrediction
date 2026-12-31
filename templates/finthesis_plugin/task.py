"""Task scaffold: explicit target and settled endpoint, no model access."""
from finthesis.components.tasks.returns import LogReturnTask
from finthesis.components.tasks.targets import validate_request
from finthesis.core.contracts import ComponentManifest,TaskDefinition,TaskRequest
from finthesis.core.registry import Compatibility,ComponentDescriptor

MANIFEST=ComponentManifest("template/log-return","task","0.1.0","Example log-return target","MIT",
                           ("point","utc_day","session"))


class TemplateReturnTask(LogReturnTask):
    manifest=MANIFEST
    def define(self,request: TaskRequest)->TaskDefinition:
        validate_request(request,self.manifest.id)
        return TaskDefinition(request,"point")
    # Inherit the reviewed exact calendar/settlement label builder. New target
    # implementations must provide equivalent endpoint and cutoff guarantees.


DESCRIPTOR=ComponentDescriptor(MANIFEST,"templates.finthesis_plugin.task:TemplateReturnTask",
    compatibility=Compatibility(task_outputs=("point",),horizon_units=("utc_day","session")))

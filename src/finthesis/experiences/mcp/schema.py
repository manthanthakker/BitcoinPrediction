"""Version 1 research proposal schema, for agent discovery (SDK remains authoritative)."""

def _obj(properties,required=None):
    return {"type":"object","properties":properties,
            "required":list(properties) if required is None else list(required),"additionalProperties":False}


def _ref(name): return {"$ref":"#/$defs/"+name}
def _array(items,minimum=0): return {"type":"array","items":items,"minItems":minimum}


def research_spec_schema():
    """Structural JSON Schema; semantic validation is delegated to ResearchClient."""
    text={"type":"string","minLength":1}
    stamp={"type":"string","format":"date-time"}
    nonneg={"type":"integer","minimum":0}
    sha={"type":"string","pattern":"^[a-f0-9]{64}$"}
    nullable_sha={"anyOf":[sha,{"type":"null"}]}
    def component(kind):
        return _obj({"kind":{"const":kind},"id":text,"version":text,"parameters":{"type":"object"}},
                    ("kind","id","version"))
    defs={kind:component(kind) for kind in ("dataset","feature","task","model","strategy","evaluator")}
    defs["data"]=_obj({"dataset":_ref("dataset"),"interval":_obj({"start":stamp,"end":stamp}),
                      "assets":_array(text,1),"features":_array(_ref("feature"))})
    defs["task_plan"]=_obj({"component":_ref("task"),"horizon":{"type":"integer","minimum":1},
                        "horizon_unit":{"enum":["utc_day","session"]},"price_field":text})
    defs["budget"]=_obj({"max_seconds":{"type":"integer","minimum":1},
                         "max_workers":{"type":"integer","minimum":1},
                         "max_cost_cents":nonneg,"allow_network":{"type":"boolean"}})
    forecast={"data":_ref("data"),"task":_ref("task_plan"),"model":_ref("model")}
    defs["backtest"]=_obj({"data":_ref("data"),"strategy":_ref("strategy"),
                           "evaluators":_array(_ref("evaluator"),1),
                           "initial_cash":{"type":"number","exclusiveMinimum":0},"currency":text,
                           "fee_bps":{"type":"number","minimum":0},"slippage_bps":{"type":"number","minimum":0}})
    defs["train"]=_obj(forecast)
    defs["infer"]=_obj({**forecast,"mode":{"enum":["offline","live"]},"checkpoint":nullable_sha},
                      (*forecast,"mode"))
    defs["evaluate"]=_obj({"evaluators":_array(_ref("evaluator"),1),
                           "evidence_kind":{"enum":["forecast","portfolio"]},
                           "predictions":nullable_sha,"labels":nullable_sha,
                           "task":{"anyOf":[_ref("task_plan"),{"type":"null"}]},"equity":nullable_sha},
                          ("evaluators","evidence_kind"))
    envelope={"schema_version":{"const":1},"as_of":stamp,"timezone":text,"calendar":text,
              "seed":{"type":"integer","minimum":0,"maximum":2**32-1},"budget":_ref("budget"),
              "metadata":{"type":"object"}}
    def variant(kind):
        return _obj({**envelope,"kind":{"const":kind},"plan":_ref(kind)},
                    (*[k for k in envelope if k!="metadata"],"kind","plan"))
    leafs=("backtest","train","infer","evaluate")
    defs["leaf_spec"]={"oneOf":[variant(kind) for kind in leafs]}
    defs["benchmark"]=_obj({"experiments":_array(_ref("leaf_spec"),2),"baseline":sha})
    defs["hypothesis"]=_obj({"statement":text,"benchmark":_ref("benchmark"),"candidate":sha,
                            "metric":text,"direction":{"enum":["higher","lower"]},
                            "minimum_improvement":{"type":"number","minimum":0}})
    return {"$schema":"https://json-schema.org/draft/2020-12/schema",
            "title":"Finthesis ResearchSpec v1 structural proposal schema",
            "description":"Semantic compatibility and runtime authorization are checked by the SDK.",
            "$defs":defs,"oneOf":[variant(kind) for kind in (*leafs,"benchmark","hypothesis")]}

"""Read-only local forecast API. Never trains or places trades on requests."""
from pathlib import Path
import json
import os
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse

def create_app(artifact_dir=None,experiment_dir=None):
    directory=Path(artifact_dir or os.environ.get("BTC_ARTIFACT_DIR","artifacts/run"))
    app=FastAPI(title="BTC forecasting research",version="1.0")
    def load_forecasts():
        try:
            payload=json.loads((directory/"forecast.json").read_text())
            if not isinstance(payload["forecasts"],list) or not payload["forecasts"]:
                raise ValueError("No forecasts")
            return payload
        except (OSError,ValueError,KeyError,TypeError) as exc:
            raise HTTPException(503,"Forecast artifact unavailable; run the offline forecast command") from exc
    @app.get("/health")
    def health():
        load_forecasts()
        return {"status":"ready","research_only":True}
    @app.get("/forecasts")
    def forecasts():
        return load_forecasts()
    @app.get("/forecast/{model}")
    def forecast(model:str):
        records=load_forecasts()["forecasts"]
        for record in records:
            if record.get("model")==model:
                return record
        raise HTTPException(404,"Model forecast not found")
    @app.get("/",response_class=HTMLResponse)
    def dashboard(model:str|None=None):
        from .dashboard import render_dashboard
        try:
            return render_dashboard(directory,model)
        except KeyError as exc:
            raise HTTPException(404,"Model not found") from exc
        except (ValueError,OSError,TypeError) as exc:
            raise HTTPException(503,"Dashboard artifacts unavailable or invalid") from exc
    from .research_web import attach_research_routes
    attach_research_routes(app,directory)
    from .experiment_web import attach_experiment_routes
    experiment_root=Path(experiment_dir or os.environ.get("BTC_EXPERIMENT_DIR",str(directory/"experiments") if artifact_dir else "artifacts/experiments"))
    attach_experiment_routes(app,experiment_root)
    return app

app=create_app()

"""Read-only local forecast API. Never trains or places trades on requests."""
from pathlib import Path
import json
import os
from fastapi import FastAPI,HTTPException

def create_app(artifact_dir=None):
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
    return app

app=create_app()

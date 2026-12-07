"""FastAPI service for the registered/frozen solar PV model.

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
Model source: env MLFLOW_MODEL_URI (e.g. models:/solar-pv-ac-output@champion) if set and
reachable, otherwise the frozen pipeline models/final_pipeline.joblib (exported from the registry).
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from solarpv import config as C  # noqa: E402
from solarpv.inference import load_model, model_info  # noqa: E402

_STATE = {"model": None, "source": None}


def _load():
    uri = os.getenv("MLFLOW_MODEL_URI")
    if uri:
        try:
            import mlflow.sklearn
            from solarpv.tracking import TRACKING_URI
            import mlflow
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", TRACKING_URI))
            _STATE.update(model=mlflow.sklearn.load_model(uri), source=uri)
            return
        except Exception as exc:  # fall back to the frozen file
            print(f"[warn] registry load failed ({exc}); using frozen joblib", file=sys.stderr)
    _STATE.update(model=load_model(), source=str(C.FINAL_MODEL_PATH))


@asynccontextmanager
async def lifespan(_app):
    _load()
    yield


app = FastAPI(title="Solar PV next-hour AC output", version="1.0.0", lifespan=lifespan)


class SolarInput(BaseModel):
    forecast_irradiance: float = Field(..., ge=0, le=1500, description="W/m2, must be >= 0")
    cloud_cover: float = Field(..., ge=0, le=100, description="%")
    module_temperature: float = Field(..., ge=-40, le=120, description="degC")
    soiling_index: float = Field(..., ge=0, le=100, description="%")
    inverter_efficiency: float = Field(..., ge=0, le=99, description="%, must be <= 99")
    available_capacity: float = Field(..., gt=0, le=10000, description="kW")
    shading_fraction: float = Field(..., ge=0, le=100, description="%")
    rain_expected: int = Field(..., ge=0, le=1, description="0 or 1")


@app.get("/health")
def health():
    if _STATE["model"] is None:
        _load()
    return {"status": "ok", "model_loaded": _STATE["model"] is not None, "model_source": _STATE["source"],
            "model": model_info().get("selected_candidate")}


@app.post("/predict")
def predict(x: SolarInput):
    if _STATE["model"] is None:
        _load()
    row = pd.DataFrame([x.model_dump() if hasattr(x, "model_dump") else x.dict()])[C.RAW_FEATURES]
    kw = float(_STATE["model"].predict(row)[0])
    return {"predicted_ac_power_kw": round(kw, 3), "unit": "kW"}

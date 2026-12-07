"""Offline preview of the API behaviour WITHOUT a server (used when FastAPI cannot be launched).
Runs the exact same model + validation rules the service uses. For true HTTP evidence run
`uvicorn api.main:app` and `python scripts/api_client_demo.py` (overwrites reports/api_outputs.txt)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solarpv import config as C  # noqa: E402
from solarpv.inference import load_model  # noqa: E402
from solarpv.validation import validate_record  # noqa: E402

v1 = dict(forecast_irradiance=850, cloud_cover=20, module_temperature=45, soiling_index=5,
          inverter_efficiency=97, available_capacity=450, shading_fraction=3, rain_expected=0)
v2 = dict(forecast_irradiance=300, cloud_cover=85, module_temperature=30, soiling_index=15,
          inverter_efficiency=92, available_capacity=250, shading_fraction=25, rain_expected=1)
bad = dict(v1, forecast_irradiance=-50, inverter_efficiency=99.5)
model = load_model()
out = ["[OFFLINE PREVIEW - same model & validation as the API; not an HTTP capture]"]
for name, body in [("valid #1", v1), ("valid #2", v2), ("INVALID", bad)]:
    errs = validate_record(body)
    if errs:
        out.append(f"\nPOST /predict [{name}]\n  request : {json.dumps(body)}\n  status  : 422 (rejected)\n  detail  : {errs}")
    else:
        kw = float(model.predict(pd.DataFrame([body])[C.RAW_FEATURES])[0])
        out.append(f"\nPOST /predict [{name}]\n  request : {json.dumps(body)}\n  status  : 200\n  response: {json.dumps({'predicted_ac_power_kw': round(kw,3), 'unit': 'kW'})}")
txt = "\n".join(out); print(txt)
p = ROOT / "reports" / "api_outputs.txt"
if not p.exists() or "OFFLINE PREVIEW" in p.read_text():
    p.write_text(txt)

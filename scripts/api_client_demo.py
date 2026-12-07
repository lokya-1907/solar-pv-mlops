"""Demonstrates the running API with `requests`: two valid predictions + one invalid request.
Start the server first:  uvicorn api.main:app --port 8000
Usage: python scripts/api_client_demo.py [base_url]   (writes reports/api_outputs.txt)"""
import json
import sys
from pathlib import Path

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parents[1] / "reports" / "api_outputs.txt"
valid1 = dict(forecast_irradiance=850, cloud_cover=20, module_temperature=45, soiling_index=5,
              inverter_efficiency=97, available_capacity=450, shading_fraction=3, rain_expected=0)
valid2 = dict(forecast_irradiance=300, cloud_cover=85, module_temperature=30, soiling_index=15,
              inverter_efficiency=92, available_capacity=250, shading_fraction=25, rain_expected=1)
invalid = dict(valid1, forecast_irradiance=-50, inverter_efficiency=99.5)
lines = []
r = requests.get(f"{BASE}/health", timeout=10); lines.append(f"GET /health -> {r.status_code} {r.text}")
for name, body in [("valid #1", valid1), ("valid #2", valid2), ("INVALID (irradiance<0, efficiency>99)", invalid)]:
    r = requests.post(f"{BASE}/predict", json=body, timeout=10)
    lines.append(f"\nPOST /predict [{name}]\n  request : {json.dumps(body)}\n  status  : {r.status_code}\n  response: {r.text[:600]}")
text = "\n".join(lines); print(text); OUT.write_text(text)

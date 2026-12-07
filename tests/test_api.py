"""API tests: one+ valid input, invalid inputs (irradiance < 0, inverter efficiency > 99)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)
VALID = dict(forecast_irradiance=850, cloud_cover=20, module_temperature=45, soiling_index=5,
             inverter_efficiency=97, available_capacity=450, shading_fraction=3, rain_expected=0)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid_input():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["unit"] == "kW" and body["predicted_ac_power_kw"] > 0


def test_predict_valid_input_low_light_is_smaller():
    low = dict(VALID, forecast_irradiance=150, cloud_cover=90)
    a = client.post("/predict", json=VALID).json()["predicted_ac_power_kw"]
    b = client.post("/predict", json=low).json()["predicted_ac_power_kw"]
    assert 0 <= b < a


def test_predict_invalid_negative_irradiance():
    assert client.post("/predict", json=dict(VALID, forecast_irradiance=-10)).status_code == 422


def test_predict_invalid_efficiency_above_99():
    assert client.post("/predict", json=dict(VALID, inverter_efficiency=99.5)).status_code == 422

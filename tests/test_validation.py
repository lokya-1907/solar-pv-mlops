"""Valid-input and invalid-input tests for the validation layer (pure python)."""
from solarpv.validation import validate_record

VALID = dict(forecast_irradiance=800, cloud_cover=30, module_temperature=40, soiling_index=5,
             inverter_efficiency=96, available_capacity=300, shading_fraction=5, rain_expected=0)


def test_valid_input_accepted():
    assert validate_record(VALID) == []


def test_valid_boundary_efficiency_99_accepted():
    assert validate_record({**VALID, "inverter_efficiency": 99.0}) == []


def test_invalid_negative_irradiance_rejected():
    errs = validate_record({**VALID, "forecast_irradiance": -1})
    assert any("forecast_irradiance" in e for e in errs)


def test_invalid_efficiency_above_99_rejected():
    errs = validate_record({**VALID, "inverter_efficiency": 99.1})
    assert any("inverter_efficiency" in e for e in errs)


def test_missing_field_rejected():
    rec = dict(VALID); rec.pop("cloud_cover")
    assert any("cloud_cover" in e for e in validate_record(rec))

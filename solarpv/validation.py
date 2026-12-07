"""Input validation shared by the API, predict.py and the tests (pure python/pandas)."""
import math

from . import config as C

# Hard rejection rules required by the brief + physical sanity bounds.
HARD_RULES = {
    "forecast_irradiance": (0.0, None),        # reject < 0
    "inverter_efficiency": (None, 99.0),       # reject > 99
}
# Plausible physical bounds (inclusive). Slightly generous so edge records do not fail.
SOFT_BOUNDS = {
    "forecast_irradiance": (0.0, 1500.0),
    "cloud_cover": (0.0, 100.0),
    "module_temperature": (-40.0, 120.0),
    "soiling_index": (0.0, 100.0),
    "inverter_efficiency": (0.0, 99.0),
    "available_capacity": (0.0, 10000.0),
    "shading_fraction": (0.0, 100.0),
    "rain_expected": (0.0, 1.0),
}


def validate_record(rec: dict) -> list:
    """Return list of error strings (empty list == valid)."""
    errors = []
    for col in C.RAW_FEATURES:
        if col not in rec or rec[col] is None:
            errors.append(f"{col}: missing")
            continue
        try:
            v = float(rec[col])
        except (TypeError, ValueError):
            errors.append(f"{col}: not numeric")
            continue
        if math.isnan(v) or math.isinf(v):
            errors.append(f"{col}: not finite")
            continue
        lo, hi = SOFT_BOUNDS[col]
        if v < lo:
            errors.append(f"{col}: {v} below minimum {lo}")
        if v > hi:
            errors.append(f"{col}: {v} above maximum {hi}")
        if col == "rain_expected" and v not in (0.0, 1.0):
            errors.append("rain_expected: must be 0 or 1")
    return errors

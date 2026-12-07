"""Feature engineering = the 'feature store' transformation logic (single source of truth).

The SAME FeatureBuilder is used by training, the Prefect flow, the API and predict.py, which
guarantees identical train/inference transformations. Only input columns are used - never the
target, the latent noise, or the simulator equation (no combination of all inputs with the
simulator's coefficients).  Derived features use generic, domain-standard forms only.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C

DERIVED_DEFS = {
    "effective_irradiance": "irradiance * (1 - cloud_cover/100)  [W/m2 reaching modules]",
    "temp_excess": "max(module_temperature - 25, 0)  [degC above STC]",
    "soil_shade_loss": "1 - (1 - soiling/100)*(1 - shading/100)  [combined optical loss]",
    "capacity_irradiance_kw": "available_capacity * irradiance/1000  [nameplate-scaled irradiance]",
    "capacity_inverter_kw": "available_capacity * inverter_efficiency/100  [AC-capable capacity]",
    "log_eff_irradiance": "log(effective_irradiance + 1)",
    "log_capacity_irradiance": "log(capacity_irradiance_kw + 1)",
    "log_clear_fraction": "log(1.05 - cloud_cover/100)",
    "log_temp_headroom": "log(1.2 - (module_temperature-20)/55)",
    "log_soil_headroom": "log(1.2 - soiling/100)",
    "log_shade_headroom": "log(1.2 - shading/100)",
    "log_inverter_eff": "log(inverter_efficiency/100)",
}

# Alternative feature combinations compared during experimentation
FEATURE_SETS = {
    "FS_A_raw": [],
    "FS_B_basic": ["effective_irradiance", "temp_excess", "soil_shade_loss"],
    "FS_C_capacity": ["effective_irradiance", "temp_excess", "soil_shade_loss",
                      "capacity_irradiance_kw", "capacity_inverter_kw"],
    "FS_D_logs": ["effective_irradiance", "temp_excess", "soil_shade_loss",
                  "capacity_irradiance_kw", "capacity_inverter_kw",
                  "log_eff_irradiance", "log_capacity_irradiance", "log_clear_fraction",
                  "log_temp_headroom", "log_soil_headroom", "log_shade_headroom",
                  "log_inverter_eff"],
}


def compute_derived(df: pd.DataFrame) -> pd.DataFrame:
    irr, cc = df["forecast_irradiance"], df["cloud_cover"]
    out = pd.DataFrame(index=df.index)
    out["effective_irradiance"] = irr * (1 - cc / 100.0)
    out["temp_excess"] = np.maximum(df["module_temperature"] - 25.0, 0.0)
    out["soil_shade_loss"] = 1 - (1 - df["soiling_index"] / 100.0) * (1 - df["shading_fraction"] / 100.0)
    out["capacity_irradiance_kw"] = df["available_capacity"] * irr / 1000.0
    out["capacity_inverter_kw"] = df["available_capacity"] * df["inverter_efficiency"] / 100.0
    out["log_eff_irradiance"] = np.log(out["effective_irradiance"].clip(lower=0) + 1.0)
    out["log_capacity_irradiance"] = np.log(out["capacity_irradiance_kw"].clip(lower=0) + 1.0)
    out["log_clear_fraction"] = np.log((1.05 - cc / 100.0).clip(lower=1e-3))
    out["log_temp_headroom"] = np.log((1.2 - (df["module_temperature"] - 20) / 55.0).clip(lower=1e-3))
    out["log_soil_headroom"] = np.log((1.2 - df["soiling_index"] / 100.0).clip(lower=1e-3))
    out["log_shade_headroom"] = np.log((1.2 - df["shading_fraction"] / 100.0).clip(lower=1e-3))
    out["log_inverter_eff"] = np.log((df["inverter_efficiency"] / 100.0).clip(lower=1e-3))
    return out


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless transformer: raw columns -> raw + selected derived features (DataFrame)."""

    def __init__(self, feature_set: str = "FS_D_logs"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        self.feature_names_in_list_ = list(C.RAW_FEATURES)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[C.RAW_FEATURES].astype(float)
        derived = compute_derived(X)[FEATURE_SETS[self.feature_set]]
        return pd.concat([X, derived], axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(C.RAW_FEATURES + FEATURE_SETS[self.feature_set])


def write_feature_store(splits: dict, feature_set: str, version_tag: str = "v1"):
    """Materialise engineered features for every (version, split) into feature_store/."""
    C.FEATURE_STORE_DIR.mkdir(parents=True, exist_ok=True)
    fb = FeatureBuilder(feature_set)
    frames = []
    for v, parts in splits.items():
        for name, df in parts.items():
            f = fb.transform(df)
            f.insert(0, "split", name)
            f.insert(0, "data_version", v)
            f.insert(0, C.ID_COL, df[C.ID_COL].values)
            f[C.TARGET] = df[C.TARGET].values
            frames.append(f)
    full = pd.concat(frames, ignore_index=True)
    path = C.FEATURE_STORE_DIR / f"features_{version_tag}.csv"
    full.to_csv(path, index=False)
    registry = {
        "feature_view": f"solar_pv_{version_tag}",
        "feature_set": feature_set,
        "entity_key": C.ID_COL,
        "raw_features": C.RAW_FEATURES,
        "derived_features": {k: DERIVED_DEFS[k] for k in FEATURE_SETS[feature_set]},
        "target": C.TARGET,
        "file": path.name,
        "rows": int(len(full)),
        "transform_code": "solarpv/features.py::FeatureBuilder",
        "available_feature_sets": FEATURE_SETS,
    }
    (C.FEATURE_STORE_DIR / "feature_registry.json").write_text(json.dumps(registry, indent=2))
    return path

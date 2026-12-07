"""Synthetic data generator for the solar PV problem (V1 normal, V2 monsoon/changed).

Usage:  python scripts/generate_data.py
Outputs: data/raw/solar_v1.csv, data/raw/solar_v2.csv  (deterministic given seeds 42 / 43)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarpv import config as C  # noqa: E402


def mean_response(n: dict) -> np.ndarray:
    """Ground-truth simulator (used ONLY for data generation, never as a model input)."""
    return ((100 + 400 * n["available_capacity"]) * (0.1 + 0.9 * n["forecast_irradiance"])
            * (1 - 0.4 * n["cloud_cover"]) * (1 - 0.2 * n["module_temperature"])
            * (1 - 0.25 * n["soiling_index"]) * (0.85 + 0.14 * n["inverter_efficiency"])
            * (1 - 0.35 * n["shading_fraction"]) * (1 - 0.08 * n["rain_expected"]))


def generate(version: str) -> pd.DataFrame:
    cfg = C.DATASETS[version]
    n, seed = cfg["n"], cfg["seed"]
    rng = np.random.default_rng(seed)
    u = {name: rng.random(n) for name in C.RAW_FEATURES}          # normalised U(0,1) a..h
    u["rain_expected"] = rng.binomial(1, 0.5, n).astype(float)    # Bernoulli(0.5)
    if cfg["monsoon"]:  # changed-condition replacements (a, b, g, c)
        u["forecast_irradiance"] = rng.uniform(0.0, 0.75, n)
        u["cloud_cover"] = rng.uniform(0.25, 1.0, n)
        u["shading_fraction"] = rng.uniform(0.25, 1.0, n)
        u["module_temperature"] = rng.uniform(0.0, 0.75, n)

    phys, norm = {}, {}
    for col, lo, hi in C.FEATURE_SPECS:
        v = lo + (hi - lo) * u[col]
        v = np.round(v, 2)                       # rounding of physical values
        if col == "rain_expected":
            v = np.round(v).astype(int)          # integer / binary count
        phys[col] = v
        norm[col] = (v - lo) / (hi - lo)         # recompute normalised values after rounding
    mu = mean_response(norm)
    noise = rng.normal(0.0, C.NOISE_SD, n)       # independent per record
    y = np.maximum(0.0, mu + noise)

    df = pd.DataFrame({C.ID_COL: [f"{version}_{i:04d}" for i in range(n)]})
    for col in C.RAW_FEATURES:
        df[col] = phys[col]
    df[C.TARGET] = np.round(y, 3)
    return df


def main():
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for v, cfg in C.DATASETS.items():
        df = generate(v)
        df.to_csv(C.RAW_DIR / cfg["file"], index=False)
        print(f"{v}: {df.shape} -> {C.RAW_DIR / cfg['file']}  mean y={df[C.TARGET].mean():.2f}")


if __name__ == "__main__":
    main()

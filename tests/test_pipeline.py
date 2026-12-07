"""Data generation, feature consistency (train/inference identity), leakage and predict.py tests."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from solarpv import config as C
from solarpv.features import FEATURE_SETS, FeatureBuilder, compute_derived
from solarpv.inference import load_model

ROOT = Path(__file__).resolve().parents[1]


def test_raw_datasets_schema_and_sizes():
    v1 = pd.read_csv(C.RAW_DIR / "solar_v1.csv"); v2 = pd.read_csv(C.RAW_DIR / "solar_v2.csv")
    assert len(v1) == 800 and len(v2) == 400
    assert list(v1.columns) == [C.ID_COL] + C.RAW_FEATURES + [C.TARGET]
    assert v1[C.TARGET].min() >= 0 and set(v1.rain_expected.unique()) <= {0, 1}
    for col, lo, hi in C.FEATURE_SPECS:
        assert v1[col].between(lo, hi).all() and v2[col].between(lo, hi).all()
    assert v2.cloud_cover.min() >= 25 - 1e-6 and v2.shading_fraction.min() >= 0.25 * 35 - 1e-6


def test_generator_is_deterministic():
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_data
    pd.testing.assert_frame_equal(generate_data.generate("V1"), pd.read_csv(C.RAW_DIR / "solar_v1.csv"))
    pd.testing.assert_frame_equal(generate_data.generate("V2"), pd.read_csv(C.RAW_DIR / "solar_v2.csv"))


def test_feature_store_matches_online_transform():
    fs = pd.read_csv(C.FEATURE_STORE_DIR / "features_v1.csv")
    raw = pd.concat([pd.read_csv(C.RAW_DIR / "solar_v1.csv"), pd.read_csv(C.RAW_DIR / "solar_v2.csv")])
    merged = fs.merge(raw[[C.ID_COL] + C.RAW_FEATURES], on=C.ID_COL, suffixes=("_fs", ""))
    online = FeatureBuilder("FS_D_logs").transform(merged[C.RAW_FEATURES])
    offline = merged[[c for c in fs.columns if c in online.columns]]
    np.testing.assert_allclose(online[list(offline.columns)].values, offline.values, rtol=1e-9, atol=1e-9)


def test_no_target_leakage_in_features():
    for cols in FEATURE_SETS.values():
        assert C.TARGET not in cols and C.ID_COL not in cols
    df = pd.read_csv(C.RAW_DIR / "solar_v1.csv")
    out = FeatureBuilder("FS_D_logs").transform(df[C.RAW_FEATURES])
    assert C.TARGET not in out.columns and C.ID_COL not in out.columns
    assert set(compute_derived(df[C.RAW_FEATURES]).columns) >= set(FEATURE_SETS["FS_D_logs"])


def test_frozen_model_predicts_nonnegative_and_sane():
    model = load_model()
    df = pd.read_csv(C.RAW_DIR / "solar_v2.csv")
    p = model.predict(df[C.RAW_FEATURES])
    assert (p >= 0).all() and np.sqrt(np.mean((p - df[C.TARGET]) ** 2)) < 25


def test_predict_cli_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.csv", Path(d) / "out.csv"
        pd.read_csv(C.RAW_DIR / "solar_v1.csv").head(20).drop(columns=[C.TARGET]).to_csv(inp, index=False)
        subprocess.run([sys.executable, str(ROOT / "predict.py"), "--input", str(inp), "--output", str(out)], check=True)
        res = pd.read_csv(out)
        assert list(res.columns) == ["record_id", "prediction"] and len(res) == 20 and res.prediction.notna().all()

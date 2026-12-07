"""Shared inference helpers (used by predict.py and the FastAPI service)."""
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .validation import validate_record


def load_model(path=None):
    """Load the frozen pipeline. If the pickle cannot be read (e.g. library version mismatch) the
    identical model is deterministically rebuilt from the raw data + frozen metadata."""
    path = path or C.FINAL_MODEL_PATH
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(path)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] could not unpickle model ({exc}); rebuilding from raw data", file=sys.stderr)
        from .training import fit_final_from_raw
        return fit_final_from_raw()


def predict_frame(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict(df[C.RAW_FEATURES].astype(float))


def predict_records_dataframe(model, df: pd.DataFrame):
    """Predict for a DataFrame; rows that violate validation get NaN (and an error message)."""
    errors = [validate_record(r) for r in df[C.RAW_FEATURES].to_dict("records")]
    ok = np.array([len(e) == 0 for e in errors])
    pred = np.full(len(df), np.nan)
    if ok.any():
        pred[ok] = predict_frame(model, df.loc[ok])
    return pred, errors


def model_info() -> dict:
    p = C.MODEL_DIR / "model_metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}

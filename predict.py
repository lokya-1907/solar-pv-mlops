#!/usr/bin/env python3
"""Batch inference with the frozen model.

    python predict.py --input new_records.csv --output predictions.csv

Input CSV needs the 8 feature columns (record_id optional; a target column, if present, is ignored).
Output CSV has columns: record_id, prediction  (next-hour average AC output, kW, regression).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from solarpv import config as C  # noqa: E402
from solarpv.inference import load_model, predict_records_dataframe  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="input CSV path")
    ap.add_argument("--output", required=True, help="output CSV path")
    ap.add_argument("--model", default=None, help="optional path to a .joblib pipeline")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.input)
    missing = [c for c in C.RAW_FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: input is missing required columns: {missing}")
    ids = df[C.ID_COL] if C.ID_COL in df.columns else pd.Series(range(len(df)), name=C.ID_COL)

    model = load_model(a.model)
    pred, errors = predict_records_dataframe(model, df)
    bad = [i for i, e in enumerate(errors) if e]
    for i in bad[:20]:
        print(f"[warn] row {i} ({ids.iloc[i]}) rejected: {'; '.join(errors[i])}", file=sys.stderr)
    out = pd.DataFrame({C.ID_COL: ids.values, "prediction": pred})
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"Wrote {len(out)} predictions to {a.output} ({len(bad)} rejected rows)")


if __name__ == "__main__":
    main()

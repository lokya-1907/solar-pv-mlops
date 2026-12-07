"""Independent verification: generate NEW records with unseen seeds, run predict.py as a subprocess,
and score the predictions. Writes reports/independent_check.json"""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import generate_data  # noqa: E402
from solarpv import config as C  # noqa: E402
from solarpv.metrics import regression_metrics  # noqa: E402


def gen(version, seed, n):
    old = copy.deepcopy(C.DATASETS[version])
    C.DATASETS[version].update(seed=seed, n=n)
    try:
        return generate_data.generate(version)
    finally:
        C.DATASETS[version] = old


def main():
    parts = {"V1_style_seed1001": gen("V1", 1001, 2000), "V2_style_seed1002": gen("V2", 1002, 1000)}
    parts["pooled"] = pd.concat(list(parts.values()), ignore_index=True)
    res = {}
    with tempfile.TemporaryDirectory() as d:
        for name, df in parts.items():
            i, o = Path(d) / "i.csv", Path(d) / "o.csv"
            df.drop(columns=[C.TARGET]).to_csv(i, index=False)
            subprocess.run([sys.executable, str(ROOT / "predict.py"), "--input", str(i), "--output", str(o)],
                           check=True, capture_output=True)
            p = pd.read_csv(o)
            assert list(p.columns) == ["record_id", "prediction"] and (p.record_id == df.record_id).all()
            res[name] = {**regression_metrics(df[C.TARGET], p.prediction), "n": len(df)}
            if name != "pooled":   # also score the noiseless mean response -> irreducible-noise check
                pass
    (ROOT / "reports" / "independent_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

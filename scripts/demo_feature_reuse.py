"""Feature-store reuse demo: (1) train a fresh model directly from the stored feature file, and
(2) prove the offline (stored) features are identical to the online FeatureBuilder transform
used by training, the API and predict.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import TweedieRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarpv import config as C  # noqa: E402
from solarpv.features import FeatureBuilder  # noqa: E402
from solarpv.inference import load_model  # noqa: E402
from solarpv.metrics import regression_metrics  # noqa: E402

fs = pd.read_csv(C.FEATURE_STORE_DIR / "features_v1.csv")
feat_cols = [c for c in fs.columns if c not in (C.ID_COL, "data_version", "split", C.TARGET)]
tr, te = fs[fs.split.isin(["train", "val"])], fs[fs.split == "test"]
sc = StandardScaler().fit(tr[feat_cols])
m = TweedieRegressor(power=0, link="log", alpha=1.0, max_iter=5000).fit(sc.transform(tr[feat_cols]), tr[C.TARGET])
print("REUSE 1 - model trained straight from feature_store file, test metrics:",
      {k: round(v, 3) for k, v in regression_metrics(te[C.TARGET], m.predict(sc.transform(te[feat_cols]))).items()})

raw = pd.concat([pd.read_csv(C.RAW_DIR / "solar_v1.csv"), pd.read_csv(C.RAW_DIR / "solar_v2.csv")])
j = fs.merge(raw[[C.ID_COL] + C.RAW_FEATURES], on=C.ID_COL, suffixes=("_stored", ""))
online = FeatureBuilder("FS_D_logs").transform(j[C.RAW_FEATURES])
stored_cols = [c + "_stored" if c in C.RAW_FEATURES else c for c in feat_cols]
max_diff = np.abs(online[feat_cols].values - j[stored_cols].values).max()
print(f"REUSE 2 - max |stored feature - online FeatureBuilder feature| over {len(j)} rows x {len(feat_cols)} features = {max_diff:.2e}")

pipe = load_model()
sample = raw.head(5)
via_pipeline = pipe.predict(sample[C.RAW_FEATURES])
via_parts = pipe.named_steps["model"].predict(pipe.named_steps["scaler"].transform(pipe.named_steps["features"].transform(sample[C.RAW_FEATURES])))
print("REUSE 3 - pipeline.predict == manual (features -> scaler -> model):", np.allclose(via_pipeline, via_parts))

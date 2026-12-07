"""Loading raw versions, deterministic 60/20/20 splits (seed 21), dataset fingerprints."""
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_version(version: str) -> pd.DataFrame:
    return pd.read_csv(C.RAW_DIR / C.DATASETS[version]["file"])


def file_sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def dataset_fingerprints() -> dict:
    return {v: file_sha256(C.RAW_DIR / c["file"]) for v, c in C.DATASETS.items()}


def split_version(df: pd.DataFrame) -> dict:
    """60/20/20 split with seed 21 -> dict(train, val, test) of DataFrames."""
    rest, test = train_test_split(df, test_size=C.TEST_FRAC, random_state=C.SPLIT_SEED, shuffle=True)
    train, val = train_test_split(rest, test_size=C.VAL_FRAC / (1 - C.TEST_FRAC),
                                  random_state=C.SPLIT_SEED, shuffle=True)
    return {"train": train.sort_index(), "val": val.sort_index(), "test": test.sort_index()}


def load_all_splits() -> dict:
    """Returns {version: {split: df}} plus pooled convenience via pool()."""
    out = {}
    for v in C.DATASETS:
        d = load_version(v)
        d["data_version"] = v
        out[v] = split_version(d)
    return out


def pool(splits: dict, which: str, versions=("V1", "V2")) -> pd.DataFrame:
    return pd.concat([splits[v][which] for v in versions], ignore_index=True)


def save_split_assignment(splits: dict):
    C.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for v, parts in splits.items():
        for name, df in parts.items():
            rows += [(r, v, name) for r in df[C.ID_COL]]
    pd.DataFrame(rows, columns=[C.ID_COL, "data_version", "split"]).to_csv(
        C.SPLIT_DIR / "split_assignment.csv", index=False)

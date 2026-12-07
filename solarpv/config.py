"""Central configuration: column names, physical ranges, paths, seeds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
FEATURE_STORE_DIR = ROOT / "feature_store"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

ID_COL = "record_id"
TARGET = "solar_output_kw"

# (column, low, high) in the exact order a..h used by the simulation spec
FEATURE_SPECS = [
    ("forecast_irradiance", 100.0, 1100.0),   # a  W/m2
    ("cloud_cover", 0.0, 100.0),              # b  %
    ("module_temperature", 20.0, 75.0),       # c  degC
    ("soiling_index", 0.0, 25.0),             # d  %
    ("inverter_efficiency", 85.0, 99.0),      # e  %
    ("available_capacity", 100.0, 500.0),     # f  kW
    ("shading_fraction", 0.0, 35.0),          # g  %
    ("rain_expected", 0.0, 1.0),              # h  0/1
]
RAW_FEATURES = [c for c, _, _ in FEATURE_SPECS]
RANGES = {c: (lo, hi) for c, lo, hi in FEATURE_SPECS}

DATASETS = {
    "V1": {"n": 800, "seed": 42, "monsoon": False, "file": "solar_v1.csv"},
    "V2": {"n": 400, "seed": 43, "monsoon": True, "file": "solar_v2.csv"},
}
NOISE_SD = 9.0
SPLIT_SEED = 21
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.6, 0.2, 0.2
RANDOM_STATE = 42

MODEL_NAME = "solar-pv-ac-output"
EXPERIMENT_NAME = "solar-pv-next-hour-ac-kw"
FINAL_MODEL_PATH = MODEL_DIR / "final_pipeline.joblib"

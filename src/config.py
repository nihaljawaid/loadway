"""Central configuration: paths, seed and the time-based split."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "loadway_data.csv"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"

SEED = 42
TARGET = "fare"

# Time-based split (no shuffling, so the model never trains on the future).
TRAIN_END = "2025-06-30 23:59:59"   # train: 2024-01-01 .. 2025-06-30
VAL_END = "2025-09-30 23:59:59"     # validation: 2025-07-01 .. 2025-09-30
# test: 2025-10-01 .. 2025-11-30 -> held out, NOT used in Assignment 4

N_TSCV_SPLITS = 4                   # TimeSeriesSplit folds inside the training set

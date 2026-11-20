"""Central configuration: paths, target, split boundaries.

Split boundaries follow docs/Decisions/ADR-003 Chronological Split.md.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

RAW_CSV = DATA_RAW / "metro_interstate.csv"
UCI_ID = 492

TIME_COL = "date_time"
TARGET = "traffic_volume"
HORIZON_HOURS = 1  # predict t+1 (ADR-002)

# Chronological split (ADR-003) — inclusive end dates
TRAIN_END = "2016-12-31 23:00"
VAL_END = "2017-12-31 23:00"
# test = everything after VAL_END (2018)

RANDOM_STATE = 42

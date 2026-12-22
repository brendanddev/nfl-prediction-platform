"""Settings, paths and seasons."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("NFLPRED_HOME", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "data" / "predictions"

FIRST_SEASON = 2015
BACKTEST_SEASONS = range(2018, 2025)
# Most recent complete season. Not to be scored until the model choice is frozen.
HOLDOUT_SEASON = 2025

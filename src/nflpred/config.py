"""Settings, paths and seasons."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("NFLPRED_HOME", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "data" / "predictions"
SNAPSHOTS = ROOT / "data" / "snapshots"  # tracked in git: these cannot be downloaded again

FIRST_SEASON = 2015
BACKTEST_SEASONS = range(2018, 2025)
# Most recent complete season. Not to be scored until the model choice is frozen.
HOLDOUT_SEASON = 2025

# Later injury files have no timestamp per row, so their timing cannot be confirmed.
LAST_TIMESTAMPED_INJURIES = 2024

# Model and market further apart than this is flagged on the dashboard.
GAP_FLAG = 0.10

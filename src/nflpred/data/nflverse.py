"""nflverse adapter: download, normalise, cache and record what was fetched."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import nflreadpy as nfl
import polars as pl
from nflreadpy.config import update_config

from nflpred.config import FIRST_SEASON, RAW
from nflpred.data import validate

update_config(cache_mode="off", verbose=False)  # we keep our own cache with fetch times

# Schedules keep the old codes for relocated teams; play-by-play uses the current ones.
RELOCATED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

PBP_COLUMNS = [
    "game_id", "play_id", "season", "week", "posteam", "defteam", "play_type",
    "pass", "rush", "epa", "success", "qb_dropback", "qb_epa", "cpoe",
    "two_point_attempt", "passer_id", "id", "name",
]  # fmt: skip


def _write_manifest(entries: dict) -> None:
    path = RAW / "manifest.json"
    manifest = read_manifest()
    manifest.update(entries)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def read_manifest() -> dict:
    path = RAW / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _entry(df: pl.DataFrame, origin: str, warnings: list[str]) -> dict:
    last = df.select("season", "week").unique().sort("season", "week").tail(1)
    return {
        "origin": origin,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": df.height,
        "latest_season": last["season"][0],
        "latest_week": last["week"][0],
        "warnings": warnings,
    }


def normalise_schedules(df: pl.DataFrame) -> pl.DataFrame:
    """Current team codes, plus a UTC kickoff (gameday/gametime are US Eastern)."""
    return df.with_columns(
        pl.col("home_team", "away_team").replace(RELOCATED),
        pl.concat_str("gameday", "gametime", separator=" ")
        .str.to_datetime("%Y-%m-%d %H:%M")
        .dt.replace_time_zone("America/New_York")
        .dt.convert_time_zone("UTC")
        .alias("kickoff"),
    ).sort("season", "week", "kickoff", "game_id")


def ingest(force: bool = False) -> dict:
    """Refresh schedules and the current season; older seasons download once."""
    RAW.mkdir(parents=True, exist_ok=True)
    entries = {}

    games = normalise_schedules(nfl.load_schedules().filter(pl.col("season") >= FIRST_SEASON))
    games.write_parquet(RAW / "schedules.parquet")
    entries["schedules"] = _entry(games, "nflverse load_schedules", validate.schedules(games))

    current = games["season"].max()
    wanted = [
        s for s in range(FIRST_SEASON, current + 1)
        if force or s == current or not (RAW / f"pbp_{s}.parquet").exists()
    ]  # fmt: skip

    def fetch(season: int) -> tuple[int, pl.DataFrame]:
        df = nfl.load_pbp(season).select(PBP_COLUMNS)
        df.write_parquet(RAW / f"pbp_{season}.parquet")
        return season, df

    with ThreadPoolExecutor(3) as pool:
        for season, df in pool.map(fetch, wanted):
            entries[f"pbp_{season}"] = _entry(
                df, "nflverse load_pbp", validate.pbp(df, games.filter(season=season))
            )

    # Current injury files carry no modification time, so keep what we saw and when.
    injuries = nfl.load_injuries(current)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    snapshots = RAW / "snapshots"
    snapshots.mkdir(exist_ok=True)
    injuries.write_parquet(snapshots / f"injuries_{current}_{stamp}.parquet")
    entries["injuries"] = _entry(injuries, "nflverse load_injuries (timestamped snapshot)", [])

    _write_manifest(entries)
    return entries


def load_games() -> pl.DataFrame:
    return pl.read_parquet(RAW / "schedules.parquet")


def load_pbp() -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted(RAW.glob("pbp_*.parquet"))])

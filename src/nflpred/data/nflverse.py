"""nflverse adapter: download, normalise, cache and record what was fetched."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import nflreadpy as nfl
import polars as pl
from nflreadpy.config import update_config

from nflpred.config import FIRST_SEASON, LAST_TIMESTAMPED_INJURIES, RAW, SNAPSHOTS
from nflpred.data import starters, validate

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


def published_at(df: pl.DataFrame) -> str | None:
    """When nflverse published the file, from its own metadata. Read before any filter()."""
    stamp = nfl.get_metadata(df).get("nflverse_timestamp", "")
    text, _, zone = stamp.rpartition(" ")
    hours = {"EST": -5, "EDT": -4, "UTC": 0}.get(zone)
    if hours is None:
        return None
    local = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    return local.replace(tzinfo=timezone(timedelta(hours=hours))).astimezone(UTC).isoformat()


def _entry(df: pl.DataFrame, origin: str, published: str | None, warnings: list[str]) -> dict:
    last = df.select("season", "week").unique().sort("season", "week").tail(1)
    return {
        "origin": origin,
        "published_at": published,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": df.height,
        "latest_season": last["season"][0],
        "latest_week": last["week"][0],
        "warnings": warnings,
    }


def save_snapshot(df: pl.DataFrame, name: str, folder: Path = SNAPSHOTS) -> Path | None:
    """Keep a dated copy of a file whose history nflverse does not publish.

    Never overwrites. Returns None, saving nothing, if the newest copy has the same content.
    """
    folder.mkdir(parents=True, exist_ok=True)
    newest = max(folder.glob(f"{name}_*.parquet"), default=None)
    if newest and pl.read_parquet(newest).equals(df):
        return None
    path = folder / f"{name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.parquet"
    with path.open("xb") as f:  # x: fail if it exists
        df.write_parquet(f)
    return path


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

    raw = nfl.load_schedules()
    games = normalise_schedules(raw.filter(pl.col("season") >= FIRST_SEASON))
    games.write_parquet(RAW / "schedules.parquet")
    entries["schedules"] = _entry(
        games, "nflverse load_schedules", published_at(raw), validate.schedules(games)
    )

    current = games["season"].max()
    wanted = [
        s for s in range(FIRST_SEASON, current + 1)
        if force or s == current or not (RAW / f"pbp_{s}.parquet").exists()
    ]  # fmt: skip

    def fetch(season: int) -> tuple[int, pl.DataFrame, str | None]:
        full = nfl.load_pbp(season)
        df = full.select(PBP_COLUMNS)
        df.write_parquet(RAW / f"pbp_{season}.parquet")
        return season, df, published_at(full)

    with ThreadPoolExecutor(3) as pool:
        for season, df, published in pool.map(fetch, wanted):
            entries[f"pbp_{season}"] = _entry(
                df,
                "nflverse load_pbp",
                published,
                validate.pbp(df, games.filter(season=season)),
            )

    # Current injury files carry no modification time, so keep what we saw and when.
    injuries = nfl.load_injuries(current)
    injuries.write_parquet(RAW / "injuries.parquet")
    save_snapshot(injuries, f"injuries_{current}")
    entries["injuries"] = _entry(
        injuries, "nflverse load_injuries (kept in data/snapshots)", published_at(injuries), []
    )

    charts = nfl.load_depth_charts(current)
    depth = latest_quarterback_depth(charts)
    depth.write_parquet(RAW / "depth_qb.parquet")
    entries["depth_qb"] = _entry(
        depth.with_columns(season=pl.lit(current), week=pl.lit(None, pl.Int32)),
        "nflverse load_depth_charts, newest quarterback listing per team",
        published_at(charts),
        [],
    )

    quarterbacks = (
        nfl.load_players()
        .filter((pl.col("position") == "QB") & (pl.col("last_season") >= FIRST_SEASON))
        .select("gsis_id", "display_name", "latest_team", "last_season")
        .drop_nulls("gsis_id")
        .with_columns(pl.col("latest_team").replace(RELOCATED))
    )
    quarterbacks.write_parquet(RAW / "quarterbacks.parquet")

    _write_manifest(entries)
    return entries


def latest_quarterback_depth(charts: pl.DataFrame) -> pl.DataFrame:
    """Each team's newest quarterback order: team, gsis_id, rank, seen."""
    return (
        charts.filter((pl.col("pos_abb") == "QB") & pl.col("gsis_id").is_not_null())
        .with_columns(
            pl.col("team").replace(RELOCATED),
            pl.col("dt")
            .str.to_datetime("%Y-%m-%dT%H:%M:%SZ")
            .dt.replace_time_zone("UTC")
            .alias("seen"),
        )
        .filter(pl.col("seen") == pl.col("seen").max().over("team"))
        .select("team", "gsis_id", pl.col("pos_rank").alias("rank"), "seen")
        .sort("team", "rank")
    )


def load_games() -> pl.DataFrame:
    """The schedule, with wrong starters of finished games corrected from play-by-play."""
    names = dict(load_quarterbacks().select("gsis_id", "display_name").iter_rows())
    return starters.correct_finished(pl.read_parquet(RAW / "schedules.parquet"), load_pbp(), names)


def load_injuries() -> pl.DataFrame:
    """The current season's injury reports, as last fetched."""
    path = RAW / "injuries.parquet"
    if path.exists():
        return pl.read_parquet(path)
    schema = {"season": pl.Int32, "week": pl.Int32, "team": pl.String}
    return pl.DataFrame(schema=schema | {"gsis_id": pl.String, "report_status": pl.String})


def load_quarterback_depth() -> pl.DataFrame:
    path = RAW / "depth_qb.parquet"
    if path.exists():
        return pl.read_parquet(path)
    schema = {"team": pl.String, "gsis_id": pl.String, "rank": pl.Int32}
    return pl.DataFrame(schema=schema | {"seen": pl.Datetime("us", "UTC")})


def load_quarterbacks() -> pl.DataFrame:
    """Every quarterback on a roster since 2015, whether or not he has started."""
    path = RAW / "quarterbacks.parquet"
    if path.exists():
        return pl.read_parquet(path)
    text = {c: pl.String for c in ("gsis_id", "display_name", "latest_team")}
    return pl.DataFrame(schema=text | {"last_season": pl.Int32})


def load_pbp() -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted(RAW.glob("pbp_*.parquet"))])


def _history(name: str, load, columns: list[str]) -> pl.DataFrame:
    """Finished seasons with injury timestamps, downloaded once."""
    path = RAW / f"{name}.parquet"
    if not path.exists():
        seasons = range(FIRST_SEASON, LAST_TIMESTAMPED_INJURIES + 1)
        with ThreadPoolExecutor(3) as pool:
            frames = list(pool.map(load, seasons))
        # Column types differ between seasons, so select and cast before joining them up.
        df = pl.concat(
            f.select(columns).with_columns(
                pl.col("season", "week").cast(pl.Int32), pl.col("team").replace(RELOCATED)
            )
            for f in frames
        )
        df.write_parquet(path)
        _write_manifest({name: _entry(df, f"nflverse {load.__name__}", None, [])})
    return pl.read_parquet(path)


def load_injury_history() -> pl.DataFrame:
    columns = ["season", "week", "team", "gsis_id", "position", "report_status", "date_modified"]
    return _history("injury_history", nfl.load_injuries, columns)


def load_snap_history() -> pl.DataFrame:
    """Snap shares per player and game, with gsis_id added."""
    columns = ["game_id", "season", "week", "team", "pfr_player_id", "offense_pct", "defense_pct"]
    snaps = _history("snap_history", nfl.load_snap_counts, columns)
    path = RAW / "player_ids.parquet"
    if not path.exists():
        ids = nfl.load_players().select("pfr_id", "gsis_id").drop_nulls()
        ids.unique("pfr_id", keep="first", maintain_order=True).write_parquet(path)
    ids = pl.read_parquet(path)
    return snaps.join(ids, left_on="pfr_player_id", right_on="pfr_id", how="left")

"""Checks run at ingest. They return warnings rather than raising: a late file is normal."""

import polars as pl


def schedules(games: pl.DataFrame) -> list[str]:
    out = []
    if games["game_id"].n_unique() != games.height:
        out.append("duplicate game_id")
    done = games.filter(pl.col("result").is_not_null())
    for col in ("home_moneyline", "away_moneyline", "home_qb_id", "away_qb_id"):
        n = done[col].null_count()
        if n:
            out.append(f"{n} completed game(s) missing {col}")
    # nflverse has had flipped spreads before. We price the market from moneylines, not spreads.
    home_line = pl.col("home_moneyline") - pl.col("away_moneyline")  # negative: home favoured
    flipped = games.filter(
        (pl.col("spread_line").abs() >= 1.5) & (pl.col("spread_line") * home_line > 0)
    )
    if flipped.height:
        ids = flipped["game_id"].to_list()
        out.append(
            f"{len(ids)} game(s) where spread and moneyline favour different teams: {ids[:5]}"
        )
    # Features treat weeks as ordered in time, so a week must not start before the last one ends.
    weeks = (
        games.group_by("season", "week")
        .agg(pl.col("kickoff").min().alias("start"), pl.col("kickoff").max().alias("end"))
        .sort("season", "week")
        .filter(pl.col("start") <= pl.col("end").shift(1))
    )
    out += [f"season {s} week {w} overlaps the previous week" for s, w in
            weeks.select("season", "week").iter_rows()]  # fmt: skip
    return out


def missing_pbp(pbp: pl.DataFrame, games: pl.DataFrame) -> list[str]:
    """Completed games that have no play-by-play yet."""
    done = games.filter(pl.col("result").is_not_null())
    return sorted(set(done["game_id"]) - set(pbp["game_id"]))


def pbp(plays: pl.DataFrame, games: pl.DataFrame) -> list[str]:
    out = []
    if plays.select("game_id", "play_id").is_duplicated().any():
        out.append("duplicate plays")
    if missing := missing_pbp(plays, games):
        out.append(f"{len(missing)} completed game(s) without play-by-play: {missing[:5]}")
    unknown = set(plays["posteam"].drop_nulls()) - set(games["home_team"]) - set(games["away_team"])
    if unknown:
        out.append(f"unknown teams: {sorted(unknown)}")
    return out

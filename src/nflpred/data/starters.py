"""Fixes finished games whose listed starting quarterback never took a dropback."""

import polars as pl


def correct_finished(
    games: pl.DataFrame, plays: pl.DataFrame, names: dict[str, str]
) -> pl.DataFrame:
    """Replace such a starter with the quarterback who took the team's first dropback.

    A starter who took even one dropback is kept, so one hurt early still counts as the starter.
    Games without a result or play-by-play are left alone. home_qb_corrected and
    away_qb_corrected mark the changes.
    """
    dropbacks = plays.filter((pl.col("qb_dropback") == 1) & pl.col("id").is_not_null())
    played = set(dropbacks.select("game_id", "posteam", "id").iter_rows())
    # A receiver or punter can throw the first pass, so look at quarterbacks only.
    first = {
        (g, team): qb
        for g, team, qb in dropbacks.filter(pl.col("id").is_in(list(names)))
        .sort("play_id", descending=True)
        .select("game_id", "posteam", "id")
        .iter_rows()
    }
    for side in ("home", "away"):
        ids, labels, changed = [], [], []
        for g, team, qb, name, result in games.select(
            "game_id", f"{side}_team", f"{side}_qb_id", f"{side}_qb_name", "result"
        ).iter_rows():
            actual = first.get((g, team))
            wrong = result is not None and actual is not None and (g, team, qb) not in played
            ids.append(actual if wrong else qb)
            labels.append(names[actual] if wrong else name)
            changed.append(wrong)
        games = games.with_columns(
            pl.Series(f"{side}_qb_id", ids, dtype=pl.String),
            pl.Series(f"{side}_qb_name", labels, dtype=pl.String),
            pl.Series(f"{side}_qb_corrected", changed, dtype=pl.Boolean),
        )
    return games

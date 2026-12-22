"""Facts fixed by the schedule: rest, venue and division."""

import polars as pl

COLUMNS = ["rest_diff", "home_field", "home_field_division"]


def build(games: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    home = (pl.col("location") == "Home").cast(pl.Int64)
    return games.select(
        "game_id",
        (pl.col("home_rest") - pl.col("away_rest")).clip(-7, 7).alias("rest_diff"),
        home.alias("home_field"),
        # Division games have no favoured side of their own; they change home advantage.
        (home * pl.col("div_game")).alias("home_field_division"),
    )

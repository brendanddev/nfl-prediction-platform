"""Walk forward week by week: train on every earlier week, predict the next one."""

from collections.abc import Iterable

import polars as pl

from nflpred.config import HOLDOUT_SEASON


def run(
    features: pl.DataFrame, models: list, seasons: Iterable[int], allow_holdout: bool = False
) -> pl.DataFrame:
    """One row per completed game and a p_<model> column each. Ties are kept; score without them."""
    seasons = list(seasons)
    if HOLDOUT_SEASON in seasons and not allow_holdout:
        raise ValueError(f"{HOLDOUT_SEASON} is held out until the model choice is frozen")
    done = features.filter(pl.col("result").is_not_null())
    out = []
    weeks = done.filter(pl.col("season").is_in(seasons)).select("season", "week").unique()
    for season, week in weeks.sort("season", "week").iter_rows():
        before = (pl.col("season") < season) | (
            (pl.col("season") == season) & (pl.col("week") < week)
        )
        train = done.filter(before)
        test = done.filter((pl.col("season") == season) & (pl.col("week") == week))
        out.append(
            test.select("game_id", "season", "week", "home_team", "away_team", "result")
            .with_columns(
                pl.Series(f"p_{m.name}", m.fit(train).predict_proba(test)) for m in models
            )
        )  # fmt: skip
    return pl.concat(out)

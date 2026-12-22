"""Starting quarterback rated on EPA per dropback and CPOE, each with measured shrinkage.

CPOE is completion percentage over expected, in points, on throws that have one. Shrinkage was
measured on 2015-2017 only, before the backtest: the prior weight is the play-to-play variance
divided by the variance between quarterbacks, and the prior mean is the average of quarterbacks
with under 200 dropbacks. Weeks are walked in order and read before their plays are added.
"""

import polars as pl

from nflpred.features.quarterback import DECAY

# stat -> (play-by-play column, prior mean, prior weight in plays)
STATS = {"qbr_epa": ("qb_epa", -0.12, 260), "qbr_cpoe": ("cpoe", -1.8, 285)}
COLUMNS = [f"{s}_diff" for s in STATS]


def build(games: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    dropbacks = plays.filter((pl.col("qb_dropback") == 1) & pl.col("id").is_not_null())
    out = games.select("game_id")
    for stat, (column, mean, weight) in STATS.items():
        rated = _build_one(games, dropbacks, stat, column, mean, weight)
        out = out.join(rated, on="game_id", validate="1:1")
    return out


def _build_one(
    games: pl.DataFrame, dropbacks: pl.DataFrame, stat: str, column: str, mean: float, prior: int
) -> pl.DataFrame:
    by_game: dict[str, list] = {}
    for g, *row in (
        dropbacks.filter(pl.col(column).is_not_null())
        .group_by("game_id", "id")
        .agg(pl.col(column).sum().alias("total"), pl.len().alias("n"))
        .sort("game_id", "id")
        .iter_rows()
    ):
        by_game.setdefault(g, []).append(row)
    total: dict[str, float] = {}
    count: dict[str, float] = {}

    def rating(qb: str | None) -> float:
        return (total.get(qb, 0.0) + prior * mean) / (count.get(qb, 0.0) + prior)

    rows = []
    ordered = games.sort("season", "week", "game_id")
    for _, week in ordered.group_by("season", "week", maintain_order=True):
        records = week.select("game_id", "home_qb_id", "away_qb_id", "result").rows()
        for g, home, away, _ in records:
            h, a = rating(home), rating(away)
            rows.append((g, h, a, h - a))
        for g, _, _, result in records:
            if result is None:
                continue
            for qb, value, n in by_game.get(g, []):
                total[qb] = total.get(qb, 0.0) * DECAY + value
                count[qb] = count.get(qb, 0.0) * DECAY + n
    names = [f"home_{stat}", f"away_{stat}", f"{stat}_diff"]
    return pl.DataFrame(rows, schema=["game_id", *names], orient="row")

"""Team offence and defence: recency-weighted EPA/play and success rate, pass and rush.

Within a season, each game's plays are discounted by DECAY per later game. The average is
pulled toward a prior worth PRIOR_PLAYS plays: last season's final rating, shrunk toward the
league mean. Weeks are walked in order and a week's features are read before its results are
added, so a game never sees itself or anything later.
"""

import numpy as np
import polars as pl

DECAY = 0.5 ** (1 / 8)  # half-life of 8 games
PRIOR_PLAYS = 140  # about 4 games of pass plays
CARRY_OVER = 0.6  # share of last season's distance from average that is kept

METRICS = [
    f"{side}_{kind}_{stat}"
    for side in ("off", "def")
    for kind in ("pass", "rush")
    for stat in ("epa", "success")
]
# For def_* metrics the value is what the defence allowed, so lower is better.
COLUMNS = [f"{m}_diff" for m in METRICS]
START = np.array([0.0, 0.45, 0.0, 0.45] * 2)


def team_games(plays: pl.DataFrame) -> pl.DataFrame:
    """Per game and offence: play counts and EPA/success totals, pass and rush."""
    plays = plays.filter(
        pl.col("posteam").is_not_null()
        & pl.col("epa").is_not_null()
        & (pl.col("two_point_attempt").fill_null(0) == 0)
    )
    aggs = []
    for kind in ("pass", "rush"):
        on = pl.col(kind) == 1
        aggs += [
            on.sum().cast(pl.Float64).alias(f"{kind}_n"),
            pl.col("epa").filter(on).sum().alias(f"{kind}_epa"),
            pl.col("success").filter(on).sum().alias(f"{kind}_success"),
        ]
    return plays.group_by("game_id", "posteam", "defteam").agg(aggs)


def build(games: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    totals = {
        (g, off): (
            dfn,
            np.array([pe, ps, re, rs]),
            np.array([pn, pn, rn, rn]),
        )
        for g, off, dfn, pn, pe, ps, rn, re, rs in team_games(plays)
        .select("game_id", "posteam", "defteam", "pass_n", "pass_epa", "pass_success",
                "rush_n", "rush_epa", "rush_success")
        .iter_rows()
    }  # fmt: skip
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    prior = np.tile(START, (len(teams), 1))
    total = np.zeros_like(prior)
    weight = np.zeros_like(prior)

    def ratings() -> np.ndarray:
        return (total + PRIOR_PLAYS * prior) / (weight + PRIOR_PLAYS)

    rows = []
    season = None
    ordered = games.sort("season", "week", "game_id")
    for (s, _), week in ordered.group_by("season", "week", maintain_order=True):
        if season is not None and s != season:
            final = ratings()
            mean = final.mean(axis=0)
            prior = mean + CARRY_OVER * (final - mean)
            total[:] = 0
            weight[:] = 0
        season = s

        now = ratings()
        for g, home, away in week.select("game_id", "home_team", "away_team").iter_rows():
            h, a = now[idx[home]], now[idx[away]]
            rows.append((g, *h, *a, *(h - a)))

        done = week.filter(pl.col("result").is_not_null())
        for g, home, away in done.select("game_id", "home_team", "away_team").iter_rows():
            for off in (home, away):
                if (g, off) not in totals:
                    continue  # play-by-play not published yet
                dfn, sums, counts = totals[g, off]
                for team, part in ((off, slice(0, 4)), (dfn, slice(4, 8))):
                    i = idx[team]
                    total[i, part] = total[i, part] * DECAY + sums
                    weight[i, part] = weight[i, part] * DECAY + counts

    names = [f"home_{m}" for m in METRICS] + [f"away_{m}" for m in METRICS] + COLUMNS
    return pl.DataFrame(rows, schema=["game_id", *names], orient="row")

"""Opponent-adjusted EPA/play, pass and rush, by ridge regression.

Each game's EPA/play is modelled as league mean + home edge + offence + defence, weighted by
plays and recency. The penalty is the same PRIOR_PLAYS pull toward last season's shrunk rating
that strength.py uses, so the only difference from the raw ratings is who the games were
against. Weeks are walked in order and read before their results are added.
"""

import numpy as np
import polars as pl

from nflpred.features.strength import CARRY_OVER, DECAY, PRIOR_PLAYS, team_games

METRICS = ["adj_off_pass_epa", "adj_off_rush_epa", "adj_def_pass_epa", "adj_def_rush_epa"]
# For def metrics the value is what the defence allows, so lower is better.
COLUMNS = [f"{m}_diff" for m in METRICS]


def build(games: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    totals: dict[str, list] = {}
    cols = ["game_id", "posteam", "defteam", "pass_n", "pass_epa", "rush_n", "rush_epa"]
    for g, *row in team_games(plays).select(cols).sort("game_id", "posteam").iter_rows():
        totals.setdefault(g, []).append(row)
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    size = 2 + 2 * k  # league mean, home edge, offences, defences

    # Column 0 is pass, column 1 is rush.
    prior = np.zeros((2, size))
    xtx = np.zeros((2, size, size))
    xty = np.zeros((2, size))

    def solve() -> np.ndarray:
        """Ridge estimate, shrunk toward the prior instead of toward zero."""
        gap = xty - np.einsum("mij,mj->mi", xtx, prior)
        return prior + np.linalg.solve(xtx + PRIOR_PLAYS * np.eye(size), gap[..., None])[..., 0]

    rows = []
    season = None
    ordered = games.sort("season", "week", "game_id")
    for (s, _), week in ordered.group_by("season", "week", maintain_order=True):
        if season is not None and s != season:
            prior = solve()
            for part in (slice(2, 2 + k), slice(2 + k, size)):
                centre = prior[:, part].mean(axis=1, keepdims=True)
                prior[:, part] = CARRY_OVER * (prior[:, part] - centre)
            xtx[:] = 0
            xty[:] = 0
        season = s

        now = solve()
        offence, defence = now[:, 2 : 2 + k], now[:, 2 + k :]
        ratings = np.vstack([offence, defence]).T
        for g, home, away in week.select("game_id", "home_team", "away_team").iter_rows():
            h, a = ratings[idx[home]], ratings[idx[away]]
            rows.append((g, *h, *a, *(h - a)))

        xtx *= DECAY
        xty *= DECAY
        done = week.filter(pl.col("result").is_not_null())
        for g, home, location in done.select("game_id", "home_team", "location").iter_rows():
            for off, dfn, pass_n, pass_epa, rush_n, rush_epa in totals.get(g, []):
                x = np.zeros(size)
                x[0] = 1
                if location == "Home":
                    x[1] = 0.5 if off == home else -0.5
                x[2 + idx[off]] = 1
                x[2 + k + idx[dfn]] = 1
                outer = np.outer(x, x)
                for m, (n, epa) in enumerate(((pass_n, pass_epa), (rush_n, rush_epa))):
                    xtx[m] += n * outer
                    xty[m] += epa * x

    names = [f"home_{m}" for m in METRICS] + [f"away_{m}" for m in METRICS] + COLUMNS
    return pl.DataFrame(rows, schema=["game_id", *names], orient="row")

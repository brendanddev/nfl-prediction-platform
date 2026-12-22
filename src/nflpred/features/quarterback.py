"""Starting quarterback: shrunk, recency-weighted EPA per dropback, and a change flag.

The starter comes from the schedule (or an override). For completed games that is who actually
started, which was only certain close to kickoff, so backtests assume the starter was known.
"""

import polars as pl

DECAY = 0.5 ** (1 / 16)  # half-life of 16 games played
# Measured on 2015-2017 only (before the backtest): quarterbacks with under 200 dropbacks
# averaged -0.12 against +0.05 for the league, so unknowns start below average.
PRIOR_EPA = -0.10
PRIOR_DROPBACKS = 150

COLUMNS = ["qb_epa_diff", "qb_change_diff"]


def build(games: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    dropbacks = (
        plays.filter(
            (pl.col("qb_dropback") == 1)
            & pl.col("id").is_not_null()
            & pl.col("qb_epa").is_not_null()
        )
        .group_by("game_id", "id")
        .agg(pl.col("qb_epa").sum().alias("epa"), pl.len().alias("n"))
        .sort("game_id", "id")
    )
    by_game: dict[str, list] = {}
    for g, qb, epa, n in dropbacks.iter_rows():
        by_game.setdefault(g, []).append((qb, epa, n))

    total: dict[str, float] = {}
    weight: dict[str, float] = {}
    last_starter: dict[str, str] = {}

    def rating(qb: str | None) -> float:
        return (total.get(qb, 0.0) + PRIOR_DROPBACKS * PRIOR_EPA) / (
            weight.get(qb, 0.0) + PRIOR_DROPBACKS
        )

    def changed(team: str, qb: str | None) -> int:
        previous = last_starter.get(team)
        return int(previous is not None and qb is not None and qb != previous)

    rows = []
    cols = ["game_id", "home_team", "away_team", "home_qb_id", "away_qb_id", "result"]
    ordered = games.sort("season", "week", "game_id")
    for _, week in ordered.group_by("season", "week", maintain_order=True):
        records = week.select(cols).rows()
        for g, home, away, hq, aq, _ in records:
            h, a = rating(hq), rating(aq)
            hc, ac = changed(home, hq), changed(away, aq)
            rows.append((g, h, a, hc, ac, h - a, hc - ac))
        for g, home, away, hq, aq, result in records:
            if result is None:
                continue
            last_starter.update({t: q for t, q in ((home, hq), (away, aq)) if q})
            for qb, epa, n in by_game.get(g, []):
                total[qb] = total.get(qb, 0.0) * DECAY + epa
                weight[qb] = weight.get(qb, 0.0) * DECAY + n

    names = ["home_qb_epa", "away_qb_epa", "home_qb_change", "away_qb_change", *COLUMNS]
    return pl.DataFrame(rows, schema=["game_id", *names], orient="row")

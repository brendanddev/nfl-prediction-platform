"""Snaps a team is missing through injury, for offence and defence. Quarterbacks are left out.

Each listed player counts as (chance of missing the game) x (share of snaps he had been playing),
and the sum is divided by 11 players. Only reports timestamped before kickoff are used. The
report and snap tables come from data.nflverse.load_injury_history and load_snap_history.

Players on injured reserve are not on these reports, so they are not counted.
"""

import polars as pl

from nflpred.features.strength import DECAY

# Measured on 2016-2017 only, before the backtest, for players with recent snaps.
MISS_CHANCE = {"Out": 1.0, "Doubtful": 0.99, "Questionable": 0.30}


def confirmed(reports: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """Reports proven to predate kickoff, one row per player and game (the latest).

    Rows with no timestamp, or one at or after kickoff, are dropped.
    """
    sides = pl.concat(
        games.select("season", "week", "game_id", "kickoff", pl.col(f"{s}_team").alias("team"))
        for s in ("home", "away")
    )
    return (
        reports.join(sides, on=["season", "week", "team"], how="inner")
        .filter(pl.col("date_modified").is_not_null())
        .filter(pl.col("date_modified") < pl.col("kickoff"))
        .sort("date_modified", "report_status", nulls_last=False)
        .unique(["game_id", "team", "gsis_id"], keep="last", maintain_order=True)
    )


class Injuries:
    COLUMNS = ["missing_offence_diff", "missing_defence_diff"]

    def __init__(self, reports: pl.DataFrame, snaps: pl.DataFrame):
        self.reports, self.snaps = reports, snaps

    def build(self, games: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
        reported: dict[tuple, list] = {}
        for g, team, player, position, status in (
            confirmed(self.reports, games)
            .select("game_id", "team", "gsis_id", "position", "report_status")
            .iter_rows()
        ):
            listed = reported.setdefault((g, team), [])  # an empty list still means "reported"
            if position != "QB" and status in MISS_CHANCE:
                listed.append((player, MISS_CHANCE[status]))
        played: dict[tuple, dict] = {}
        for g, team, player, offence, defence in (
            self.snaps.filter(pl.col("gsis_id").is_not_null())
            .select("game_id", "team", "gsis_id", "offense_pct", "defense_pct")
            .iter_rows()
        ):
            played.setdefault((g, team), {})[player] = (offence or 0.0, defence or 0.0)

        history: dict[str, list[float]] = {}  # player -> [offence, defence, weight]
        roster: dict[str, set[str]] = {}  # team -> players who last played for it
        last_team: dict[str, str] = {}

        def missing(game: str, team: str) -> tuple[float, float]:
            totals = [0.0, 0.0]
            for player, chance in reported[game, team]:
                offence, defence, weight = history.get(player, (0.0, 0.0, 0.0))
                if weight:
                    totals[0] += chance * offence / weight / 11
                    totals[1] += chance * defence / weight / 11
            return totals[0], totals[1]

        rows = []
        ordered = games.sort("season", "week", "game_id")
        for _, week in ordered.group_by("season", "week", maintain_order=True):
            records = week.select("game_id", "home_team", "away_team", "result").rows()
            for g, home, away, _ in records:
                known = (g, home) in reported and (g, away) in reported
                h = missing(g, home) if known else (0.0, 0.0)
                a = missing(g, away) if known else (0.0, 0.0)
                rows.append((g, known, *h, *a, h[0] - a[0], h[1] - a[1]))

            for g, home, away, result in records:
                if result is None:
                    continue
                for team in (home, away):
                    if (g, team) not in played:
                        continue
                    for player in played[g, team]:
                        old = last_team.get(player)
                        if old != team:
                            if old:
                                roster[old].discard(player)
                            roster.setdefault(team, set()).add(player)
                            last_team[player] = team
                    # Everyone on the team ages a game; those who sat out add zero snaps.
                    for player in roster[team]:
                        now = played[g, team].get(player, (0.0, 0.0))
                        past = history.get(player, [0.0, 0.0, 0.0])
                        history[player] = [
                            past[0] * DECAY + now[0],
                            past[1] * DECAY + now[1],
                            past[2] * DECAY + 1,
                        ]

        sides = [f"{s}_missing_{u}" for s in ("home", "away") for u in ("offence", "defence")]
        schema = ["game_id", "injuries_known", *sides, *self.COLUMNS]
        return pl.DataFrame(rows, schema=schema, orient="row")

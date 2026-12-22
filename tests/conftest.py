"""A small synthetic league, so tests need no network."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


@pytest.fixture
def league() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Three seasons of ten weeks. The last two weeks of the last season are unplayed."""
    rng = np.random.default_rng(1)
    strength = dict(zip(TEAMS, rng.normal(0, 0.15, len(TEAMS)), strict=True))
    games, plays = [], []
    for season in (2016, 2017, 2018):
        for week in range(1, 11):
            order = rng.permutation(TEAMS)
            for i in range(0, len(TEAMS), 2):
                home, away = order[i], order[i + 1]
                played = not (season == 2018 and week > 8)
                gid = f"{season}_{week:02d}_{away}_{home}"
                result = round(rng.normal(20 * (strength[home] - strength[away]) + 2, 10)) or 1
                backup = week % 4 == 0
                games.append({
                    "game_id": gid, "season": season, "week": week,
                    "kickoff": datetime(season, 9, 1, 17, tzinfo=UTC) + timedelta(weeks=week),
                    "home_team": home, "away_team": away, "location": "Home",
                    "home_rest": 7, "away_rest": 7, "div_game": i % 4 // 2,
                    "result": result if played else None,
                    "home_score": 50 + result if played else None,
                    "away_score": 50 if played else None,
                    "home_moneyline": -150, "away_moneyline": 130, "spread_line": 3.0,
                    "home_qb_id": f"00-{home}{int(backup)}", "home_qb_name": f"QB {home}",
                    "away_qb_id": f"00-{away}0", "away_qb_name": f"QB {away}",
                })  # fmt: skip
                if not played:
                    continue
                for off, dfn in ((home, away), (away, home)):
                    for n in range(30):
                        epa = rng.normal(strength[off], 1)
                        is_pass = n % 2
                        plays.append({
                            "game_id": gid, "play_id": len(plays), "season": season, "week": week,
                            "posteam": off, "defteam": dfn, "epa": epa, "qb_epa": epa,
                            "success": float(epa > 0), "pass": float(is_pass),
                            "rush": float(1 - is_pass), "qb_dropback": float(is_pass),
                            "two_point_attempt": 0.0,
                            "cpoe": 20 * epa if is_pass else None,
                            "id": f"00-{off}0" if is_pass else None,
                        })  # fmt: skip
    return pl.DataFrame(games), pl.DataFrame(plays)

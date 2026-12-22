import numpy as np
import polars as pl

from nflpred.features import opponent


def test_schedule_strength_is_removed():
    """Two equal offences: one met only bad defences, the other only good ones."""
    offence = {"EASY": 0.2, "HARD": 0.2, "X": 0.0, "Y": 0.0, "BAD": 0.0, "GOOD": 0.0}
    defence = {"EASY": 0.0, "HARD": 0.0, "X": 0.0, "Y": 0.0, "BAD": 0.3, "GOOD": -0.3}
    pairs = {
        0: [("EASY", "BAD"), ("HARD", "GOOD"), ("X", "Y")],
        1: [("EASY", "BAD"), ("HARD", "GOOD"), ("Y", "X")],
        2: [("X", "BAD"), ("Y", "GOOD"), ("EASY", "HARD")],
        3: [("X", "GOOD"), ("Y", "BAD"), ("HARD", "EASY")],
    }
    games, plays = [], []
    for week in range(1, 18):
        for home, away in pairs[week % 4]:
            gid = f"{week}_{home}"
            games.append({"game_id": gid, "season": 2020, "week": week, "home_team": home,
                          "away_team": away, "location": "Neutral",
                          "result": 1 if week < 17 else None})  # fmt: skip
            if week == 17:
                continue
            for off, dfn in ((home, away), (away, home)):
                epa = offence[off] + defence[dfn]
                plays += [{"game_id": gid, "posteam": off, "defteam": dfn, "epa": epa,
                           "success": 0.0, "pass": float(p), "rush": float(1 - p),
                           "two_point_attempt": 0.0}
                          for p in (0, 1) for _ in range(500)]  # fmt: skip
    out = opponent.build(pl.DataFrame(games), pl.DataFrame(plays)).tail(3)
    row = out.filter(pl.col("game_id") == "17_EASY").row(0, named=True)
    rating = {"EASY": row["home_adj_off_pass_epa"]}
    row = out.filter(pl.col("game_id") == "17_HARD").row(0, named=True)
    rating["HARD"] = row["home_adj_off_pass_epa"]
    # Raw averages differ by well over 0.2 here; adjusted ones should nearly agree.
    raw = pl.DataFrame(plays).group_by("posteam").agg(pl.col("epa").mean())
    raw = dict(raw.iter_rows())
    assert raw["EASY"] - raw["HARD"] > 0.2
    assert np.isclose(rating["EASY"], rating["HARD"], atol=0.05)

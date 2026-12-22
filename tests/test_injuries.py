from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nflpred.features.injuries import Injuries, confirmed
from nflpred.features.strength import DECAY

KICKOFF = datetime(2020, 9, 13, 17, tzinfo=UTC)
REPORT = {"season": pl.Int32, "week": pl.Int32, "team": pl.String, "gsis_id": pl.String,
          "position": pl.String, "report_status": pl.String,
          "date_modified": pl.Datetime("us", "UTC")}  # fmt: skip


def games(weeks=4, last_unplayed=False):
    return pl.DataFrame([
        {"game_id": f"g{w}", "season": 2020, "week": w, "home_team": "H", "away_team": "V",
         "kickoff": KICKOFF + timedelta(weeks=w),
         "result": None if last_unplayed and w == weeks else 3}
        for w in range(1, weeks + 1)
    ], schema_overrides={"season": pl.Int32, "week": pl.Int32})  # fmt: skip


def report(week, team, player, status, position="WR", hours_before=48):
    when = None
    if hours_before is not None:
        when = KICKOFF + timedelta(weeks=week) - timedelta(hours=hours_before)
    return (2020, week, team, player, position, status, when)


def reports(*rows):
    # Both teams file a report every week; a player with no status is still a report.
    base = [report(w, t, "x", None) for w in range(1, 5) for t in ("H", "V")]
    return pl.DataFrame([*base, *rows], schema=REPORT, orient="row")


def snaps(*rows):
    return pl.DataFrame(
        [(f"g{w}", t, p, o, d) for w, t, p, o, d in rows],
        schema=["game_id", "team", "gsis_id", "offense_pct", "defense_pct"], orient="row",
    )  # fmt: skip


def value(rows, played, week=4, column="missing_offence_diff"):
    out = Injuries(reports(*rows), snaps(*played)).build(games(), None)
    return out.filter(game_id=f"g{week}")[column][0]


REGULAR = [(w, "H", "A", 0.9, 0.0) for w in (1, 2, 3, 4)]


def test_weighted_by_prior_snap_share_and_chance_of_missing():
    assert value([report(4, "H", "A", "Out")], REGULAR) == pytest.approx(0.9 / 11)
    assert value([report(4, "H", "A", "Questionable")], REGULAR) == pytest.approx(0.27 / 11)
    assert value([report(4, "H", "A", None)], REGULAR) == 0
    assert value([report(4, "H", "stranger", "Out")], REGULAR) == 0  # never played
    assert value([report(4, "H", "A", "Out", "QB")], REGULAR) == 0
    away = [(w, "V", "A", 0.0, 0.5) for w in (1, 2, 3)]
    assert value([report(4, "V", "A", "Out")], away, column="missing_defence_diff") < 0


def test_games_missed_lower_the_share():
    played = [(1, "H", "A", 1.0, 0.0), (2, "H", "B", 1.0, 0.0), (3, "H", "B", 1.0, 0.0)]
    share = DECAY**2 / (1 + DECAY + DECAY**2)
    assert value([report(4, "H", "A", "Out")], played) == pytest.approx(share / 11)


def test_only_earlier_games_count():
    """This week's snaps, and later ones, must not matter."""
    rows = [report(3, "H", "A", "Out")]
    early = [r for r in REGULAR if r[0] < 3]
    changed = [*early, (3, "H", "A", 0.1, 0.9), (4, "H", "A", 0.0, 1.0)]
    assert value(rows, REGULAR, week=3) == value(rows, changed, week=3) == value(rows, early, 3)
    assert value([report(4, "H", "A", "Out")], REGULAR) != value(
        [report(4, "H", "A", "Out")], changed
    )


@pytest.mark.parametrize("hours", [None, 0, -5])
def test_unconfirmed_timing_is_dropped(hours):
    assert value([report(4, "H", "A", "Out", hours_before=hours)], REGULAR) == 0


def test_a_late_edit_does_not_replace_the_confirmed_status():
    rows = [report(4, "H", "A", "Questionable"), report(4, "H", "A", "Out", hours_before=1)]
    assert value(rows, REGULAR) == pytest.approx(0.9 / 11)  # changed before kickoff
    rows[1] = report(4, "H", "A", "Out", hours_before=-1)
    assert value(rows, REGULAR) == pytest.approx(0.27 / 11)  # changed after kickoff
    assert confirmed(reports(*rows), games()).filter(gsis_id="A").height == 1


def test_no_confirmed_report_for_one_team_makes_the_game_neutral():
    rows = pl.DataFrame([report(4, "H", "A", "Out")], schema=REPORT, orient="row")
    out = Injuries(rows, snaps(*REGULAR)).build(games(), None).filter(game_id="g4")
    assert not out["injuries_known"][0]
    assert out["missing_offence_diff"][0] == 0


def test_future_reports_do_not_change_earlier_features():
    now = reports(report(2, "H", "A", "Out"))
    later = pl.concat([now, reports(report(4, "H", "A", "Out"), report(3, "V", "A", "Out"))])
    a, b = (Injuries(r, snaps(*REGULAR)).build(games(), None) for r in (now, later))
    early = pl.col("game_id").is_in(["g1", "g2"])
    assert_frame_equal(a.filter(early), b.filter(early))
    assert not a.equals(b)

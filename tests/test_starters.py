from datetime import UTC, datetime

import polars as pl
import pytest

from nflpred.data.starters import correct_finished
from nflpred.predict.starter_check import check

NAMES = {"A": "Al", "B": "Bo", "C": "Cy"}


def dropbacks(*rows, week=5):
    return pl.DataFrame(
        [{"game_id": "g", "season": 2026, "week": week, "posteam": team, "id": qb,
          "play_id": float(i), "qb_dropback": 1.0} for i, (team, qb) in enumerate(rows)]
    )  # fmt: skip


def game(home_qb, result=3):
    return pl.DataFrame({
        "game_id": ["g"], "home_team": ["H"], "away_team": ["V"], "result": [result],
        "home_qb_id": [home_qb], "home_qb_name": [NAMES[home_qb]],
        "away_qb_id": ["C"], "away_qb_name": ["Cy"],
    }, schema_overrides={"result": pl.Int32})  # fmt: skip


@pytest.mark.parametrize(
    ("listed", "result", "plays", "expected"),
    [
        ("A", 3, [("H", "PUNTER"), ("H", "B"), ("H", "C")], "B"),  # never played
        ("A", 3, [("H", "B"), ("H", "A")], "A"),  # one dropback is enough to keep him
        ("A", None, [("H", "B")], "A"),  # not finished
        ("A", 3, [("V", "C")], "A"),  # no plays recorded for this team
    ],
)
def test_correction(listed, result, plays, expected):
    out = correct_finished(game(listed, result), dropbacks(*plays), NAMES)
    assert (out["home_qb_id"][0], out["home_qb_name"][0]) == (expected, NAMES[expected])
    assert out["home_qb_corrected"][0] == (expected != listed)
    assert not out["away_qb_corrected"][0]


def run(qb, source="schedule", plays=None, first=None, reports=()):
    depth = pl.DataFrame(
        {"team": ["H"], "gsis_id": [first or qb], "rank": [1],
         "seen": [datetime(2026, 12, 22, tzinfo=UTC)]}
    )  # fmt: skip
    injuries = pl.DataFrame(
        [(2026, w, "H", p, s) for w, p, s in reports],
        schema=["season", "week", "team", "gsis_id", "report_status"], orient="row",
        schema_overrides={"season": pl.Int32, "week": pl.Int32, "gsis_id": pl.String,
                          "team": pl.String, "report_status": pl.String},
    )  # fmt: skip
    plays = plays if plays is not None else dropbacks(*[("H", qb)] * 5)
    return check([("H", qb, source)], 2026, 6, plays, depth, injuries, NAMES).get("H", [])


def test_no_reasons_for_a_settled_starter():
    assert run("A") == []


def test_each_reason_is_given():
    assert run("A", first="B") == ["Bo is first on the depth chart (Dec 22)"]
    assert run("A", plays=dropbacks(*[("H", "B")] * 5)) == ["did not play in week 5; Bo did"]
    benched = dropbacks(*[("H", "A")] * 9, *[("H", "B")] * 3)
    assert run("A", plays=benched) == ["Bo finished the week 5 game"]
    assert run("A", plays=dropbacks(*[("H", "A")] * 9, ("H", "B"))) == []  # a single snap
    assert run("A", reports=[(5, "A", "Out")]) == ["Out on the week 5 injury report"]


def test_newer_injury_report_replaces_the_old_one():
    assert run("A", reports=[(5, "A", "Out"), (6, "B", "Out")]) == []
    # This week's report has no statuses yet, so last week's still counts.
    assert run("A", reports=[(5, "A", "Out"), (6, "A", None)])
    assert run("A", reports=[(4, "A", "Out")]) == []


def test_override_is_only_checked_for_injury():
    benched = dropbacks(*[("H", "B")] * 5)
    assert run("A", "override", benched, first="B") == []
    assert run("A", "override", benched, "B", [(5, "A", "Questionable")]) == [
        "Questionable on the week 5 injury report"
    ]


def test_later_weeks_are_not_used():
    assert run("A", plays=dropbacks(*[("H", "B")] * 5, week=6)) == []

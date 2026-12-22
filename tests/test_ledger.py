from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from nflpred.predict import ledger, weekly

SCHEDULE = {"published_at": "2018-10-31T23:50:00+00:00", "fetched_at": "2018-11-01T00:00:00+00:00"}
ROSTER = pl.DataFrame({
    "gsis_id": ["00-R1", "00-R2", "00-R3"],
    "display_name": ["Rookie O'Neil Jr.", "Sam Twin", "Sam Twin"],
    "latest_team": ["AAA", "BBB", "CCC"], "last_season": [2018, 2018, 2018],
})  # fmt: skip
BEFORE_WEEK_9 = datetime(2018, 11, 1, tzinfo=UTC)  # week 9 kicks off on November 3


@pytest.fixture
def clock(monkeypatch, tmp_path):
    """A settable clock, with the ledger in a temporary folder."""
    state = {"now": BEFORE_WEEK_9}
    monkeypatch.setattr(ledger, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(weekly, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(ledger, "utcnow", lambda: state["now"])
    return state


def finish(games, result):
    return games.with_columns(
        pl.when(week=9, season=2018).then(pl.lit(result)).otherwise("result").alias("result"),
        pl.when(week=9, season=2018).then(20 + result).otherwise("home_score").alias("home_score"),
        pl.when(week=9, season=2018).then(20).otherwise("away_score").alias("away_score"),
    )


def test_predicts_only_the_next_week_with_required_fields(league, clock):
    rows, added, _ = weekly.predict(*league, SCHEDULE, ROSTER)
    assert len(added) == len(rows) == 6  # three games, two models
    assert {r["week"] for r in added} == {9}
    for field in ("game_id", "model_version", "p_home", "p_market", "made_at", "home_moneyline"):
        assert all(r[field] is not None for r in added)


def test_unchanged_rerun_adds_nothing_and_a_changed_line_adds_rows(league, clock):
    games, plays = league
    weekly.predict(games, plays, SCHEDULE, ROSTER)
    original = (ledger.PREDICTIONS / ledger.LEDGER).read_text()
    assert weekly.predict(games, plays, SCHEDULE, ROSTER)[1] == []
    moved = games.with_columns(home_moneyline=pl.lit(-300), away_moneyline=pl.lit(250))
    assert len(weekly.predict(moved, plays, SCHEDULE, ROSTER)[1]) == 6
    assert (ledger.PREDICTIONS / ledger.LEDGER).read_text().startswith(original)


def test_nothing_can_be_added_after_kickoff(league, clock):
    games, plays = league
    rows, _, _ = weekly.predict(games, plays, SCHEDULE, ROSTER)
    contents = (ledger.PREDICTIONS / ledger.LEDGER).read_text()
    kickoff = datetime.fromisoformat(rows[0]["kickoff"])
    for late in (kickoff, kickoff + timedelta(hours=1)):
        clock["now"] = late
        with pytest.raises(ledger.LockedError):
            ledger.add_predictions([{**rows[0], "p_home": 0.99}])
        # The weekly run moves on instead of touching games that have started.
        assert weekly.upcoming(games, late)["week"].unique().to_list() == [10]
    assert (ledger.PREDICTIONS / ledger.LEDGER).read_text() == contents


def test_the_last_prediction_before_the_actual_kickoff_counts(clock):
    kickoff = BEFORE_WEEK_9 + timedelta(days=2)
    rows = [
        {"id": str(h), "game_id": "g", "model": "m",
         "made_at": (BEFORE_WEEK_9 + timedelta(hours=h)).isoformat()} for h in (0, 24, 60)
    ]  # fmt: skip
    # The game was moved earlier after the last row was written, so that row does not count.
    assert [r["id"] for r in ledger.official(rows, {"g": kickoff})] == ["24"]


def test_grading_scores_once(league, clock):
    games, plays = league
    rows, _, _ = weekly.predict(games, plays, SCHEDULE, ROSTER)
    assert weekly.grade(games) == []
    clock["now"] += timedelta(days=5)
    done = finish(games, 7)
    grades = weekly.grade(done)
    assert len(grades) == 6
    assert all(g["outcome"] == "home" for g in grades)
    p = {(r["game_id"], r["model"]): r["p_home"] for r in rows}
    for g in grades:
        assert g["model_brier"] == pytest.approx((1 - p[g["game_id"], g["model"]]) ** 2, abs=1e-4)
    assert weekly.grade(done) == []


def test_ties_are_recorded_but_not_scored(league, clock):
    games, plays = league
    weekly.predict(games, plays, SCHEDULE, ROSTER)
    clock["now"] += timedelta(days=5)
    grades = weekly.grade(finish(games, 0))
    assert {g["outcome"] for g in grades} == {"tie"}
    assert all(g["model_log_loss"] is None and g["model_correct"] is None for g in grades)


def test_quarterback_sources(league, clock):
    games, plays = league
    week = weekly.upcoming(games, BEFORE_WEEK_9)
    home, away = week.select("home_team", "away_team").row(0)
    gid = week["game_id"][0]
    blank = games.with_columns(
        pl.when(pl.col("game_id") == gid).then(None).otherwise(c).alias(c)
        for c in ("home_qb_id", "home_qb_name", "away_qb_id", "away_qb_name")
    )
    weekly.override_quarterback(blank, ROSTER, home, f"00-{home}1", "coach said so")
    row = next(r for r in weekly.predict(blank, plays, SCHEDULE, ROSTER)[0] if r["game_id"] == gid)
    assert (row["home_qb_id"], row["home_qb_source"]) == (f"00-{home}1", "override")
    assert row["away_qb_source"] == "last_starter"
    assert row["away_qb_id"].startswith(f"00-{away}")


def test_override_accepts_names_of_quarterbacks_who_never_started(league, clock):
    games, plays = league
    row = weekly.override_quarterback(games, ROSTER, "AAA", "rookie oneil", "")
    assert (row["qb_id"], row["qb_name"]) == ("00-R1", "Rookie O'Neil Jr.")
    rows = weekly.predict(games, plays, SCHEDULE, ROSTER)[0]
    assert "Rookie O'Neil Jr." in {r[f"{s}_qb_name"] for r in rows for s in ("home", "away")}
    # A shared name goes to the team's own player, and is refused when neither is.
    assert weekly.override_quarterback(games, ROSTER, "CCC", "Sam Twin", "")["qb_id"] == "00-R3"
    with pytest.raises(ValueError, match="several players"):
        weekly.override_quarterback(games, ROSTER, "DDD", "Sam Twin", "")
    with pytest.raises(ValueError, match="AAA quarterbacks: Rookie O'Neil Jr."):
        weekly.override_quarterback(games, ROSTER, "AAA", "Nobody", "")


def test_override_saved_with_an_id_as_name_is_shown_by_name(league, clock):
    games, plays = league
    gid, home = weekly.upcoming(games, BEFORE_WEEK_9).select("game_id", "home_team").row(0)
    ledger.append(ledger.QB_OVERRIDES, [
        {"game_id": gid, "team": home, "qb_id": "00-R1", "qb_name": "00-R1"}
    ])  # fmt: skip
    row = next(r for r in weekly.predict(games, plays, SCHEDULE, ROSTER)[0] if r["game_id"] == gid)
    assert row["home_qb_name"] == "Rookie O'Neil Jr."

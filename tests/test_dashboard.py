import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from nflpred.dashboard import views
from nflpred.data import nflverse
from nflpred.evaluation import walkforward
from nflpred.features.build import FOOTBALL_COLUMNS, build
from nflpred.models.baselines import HomeAlways, Market
from nflpred.models.elo import Elo
from nflpred.models.logistic import Logistic
from nflpred.predict import ledger, weekly

NOW = datetime(2018, 11, 1, tzinfo=UTC)
PUBLISHED = "2018-10-31T23:00:00+00:00"
NEWER = "2018-11-01T06:00:00+00:00"


def manifest(folder, published):
    entry = {"origin": "test", "published_at": published, "fetched_at": published, "rows": 1,
             "latest_season": 2018, "latest_week": 10, "warnings": ["a warning"]}  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"schedules": entry}))
    return entry


@pytest.fixture
def saved(league, monkeypatch, tmp_path):
    """Everything the dashboard reads, made from the synthetic league."""
    monkeypatch.setattr(ledger, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(ledger, "utcnow", lambda: NOW)
    monkeypatch.setattr(nflverse, "RAW", tmp_path)
    monkeypatch.setattr(views, "RAW", tmp_path)
    for module in (views, weekly):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
    games, plays = league
    games.write_parquet(tmp_path / "schedules.parquet")
    models = [Market(), Logistic(), Elo(), HomeAlways()]
    walkforward.run(build(games, plays), models, [2018]).write_parquet(
        tmp_path / "backtest.parquet"
    )
    plays.write_parquet(tmp_path / "pbp_2018.parquet")
    weekly.predict(games, plays, manifest(tmp_path, PUBLISHED), nflverse.load_quarterbacks())
    return tmp_path


def test_factors_cover_every_model_input_once():
    grouped = [c for cols in views.FACTORS.values() for c in cols]
    assert sorted(grouped) == sorted(FOOTBALL_COLUMNS)


def test_big_gap_evidence():
    record = pl.DataFrame({
        "model": ["logistic"] * 3 + ["market"], "p": [0.7, 0.3, 0.55, 0.5],
        "p_market": [0.5, 0.5, 0.5, 0.5], "won": [True, True, False, True],
    })  # fmt: skip
    e = views.big_gap_evidence(record)
    assert e["games"] == 2  # the third is only 5 points apart, the fourth is the market itself
    assert e["model_said"] == pytest.approx(0.7)
    assert e["happened"] == 0.5  # leaned home and it won, leaned away and home won
    assert views.big_gap_evidence(record, threshold=0.9) is None


def test_line_is_dated_by_the_newest_file_that_still_has_it(saved, league):
    assert views.this_week(NOW)[0]["line"]["file_time"] == PUBLISHED
    manifest(saved, NEWER)
    assert views.this_week(NOW)[0]["line"] == {
        "file_time": NEWER, "fetched_at": PUBLISHED, "moved_to": None,
    }  # fmt: skip
    # The line moves: the ledger's line now dates from the older file.
    league[0].with_columns(home_moneyline=pl.lit(-400), away_moneyline=pl.lit(320)).write_parquet(
        saved / "schedules.parquet"
    )
    line = views.this_week(NOW)[0]["line"]
    assert line["file_time"] == PUBLISHED
    assert line["moved_to"] == pytest.approx(0.8 / (0.8 + 100 / 420))
    # After kickoff the prediction is final, so there is nothing to update.
    assert views.this_week(NOW + timedelta(days=9))[0]["line"]["moved_to"] is None


def test_id_stored_as_a_name_is_displayed_as_the_name(saved):
    path = saved / ledger.LEDGER
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        r["home_qb_name"] = r["home_qb_id"] = "00-R1"
    stored = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(stored)
    pl.DataFrame({"gsis_id": ["00-R1"], "display_name": ["Real Name"], "latest_team": ["AAA"],
                  "last_season": [2018]}).write_parquet(saved / "quarterbacks.parquet")  # fmt: skip
    assert {g["home_qb_name"] for g in views.this_week(NOW)} == {"Real Name"}
    assert path.read_text() == stored


def test_starter_doubt_is_shown_without_changing_the_prediction(saved, monkeypatch):
    path = saved / ledger.LEDGER
    stored = path.read_text()
    game = views.this_week(NOW)[0]
    pl.DataFrame({
        "season": [2018], "week": [8], "team": [game["home_team"]],
        "gsis_id": [game["home_qb_id"]], "report_status": ["Out"],
    }).write_parquet(saved / "injuries.parquet")  # fmt: skip
    after = views.this_week(NOW)[0]
    assert "Out on the week 8 injury report" in after["starter_doubts"]["home"]
    assert (after["home_qb_id"], after["p_home"]) == (game["home_qb_id"], game["p_home"])
    this_week = views.this_week
    with monkeypatch.context() as m:
        m.setattr(views, "this_week", lambda now: this_week(NOW))  # the page uses today's date
        at = AppTest.from_string("from nflpred.dashboard import app\napp.page_week()").run()
    assert not at.exception
    assert any("may be wrong" in m.value and "Out on" in m.value for m in at.markdown)
    assert path.read_text() == stored
    # Once the game has started there is nothing left to check.
    assert not views.this_week(NOW + timedelta(days=9))[0]["starter_doubts"]


def test_unrecorded_publish_time_is_not_replaced_by_the_fetch_time():
    row = {"home_moneyline": 1, "away_moneyline": 2, "line_fetched_at": NEWER}
    current = {"home_moneyline": 3, "away_moneyline": 2, "p_market": 0.5}
    assert views.market_line(row, current, NEWER, locked=False)["file_time"] is None


def test_live_record_matches_grades(saved, league):
    assert views.live_record() is None
    weekly.grade(league[0].with_columns(
        pl.when(week=9, season=2018).then(pl.lit(3)).otherwise("result").alias("result")
    ))  # fmt: skip
    record = views.live_record()
    assert sorted(record["model"].unique()) == ["elo", "logistic", "market"]
    assert record.height == 9 and record["won"].all()


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("page", ["page_week", "page_record", "page_team", "page_sources"])
def test_pages_render(saved, league, page, graded):
    if graded:
        weekly.grade(league[0].with_columns(
            pl.when(week=9, season=2018).then(pl.lit(3)).otherwise("result").alias("result")
        ))  # fmt: skip
    script = f"from nflpred.dashboard import app\napp.{page}()"
    at = AppTest.from_string(script, default_timeout=20).run()
    assert not at.exception
    assert at.title


def test_snapshots_are_never_overwritten(tmp_path):
    a, b = pl.DataFrame({"x": [1]}), pl.DataFrame({"x": [2]})
    first = nflverse.save_snapshot(a, "injuries_2026", tmp_path)
    assert nflverse.save_snapshot(a, "injuries_2026", tmp_path) is None  # nothing new
    contents = first.read_bytes()
    try:
        nflverse.save_snapshot(b, "injuries_2026", tmp_path)
    except FileExistsError:
        pass  # same second: refused rather than overwritten
    assert first.read_bytes() == contents


def test_publish_time_is_converted_to_utc(monkeypatch):
    meta = {"nflverse_timestamp": "2026-12-22 16:16:00 EST"}
    monkeypatch.setattr(nflverse.nfl, "get_metadata", lambda df: meta)
    assert nflverse.published_at(pl.DataFrame()) == "2026-12-22T21:16:00+00:00"
    meta["nflverse_timestamp"] = "2026-09-22 16:16:00 EDT"
    assert nflverse.published_at(pl.DataFrame()) == "2026-09-22T20:16:00+00:00"
    meta.clear()
    assert nflverse.published_at(pl.DataFrame()) is None

import numpy as np
import polars as pl
import pytest

from nflpred.data.nflverse import normalise_schedules
from nflpred.evaluation import metrics
from nflpred.features.build import FOOTBALL_COLUMNS, build
from nflpred.models.baselines import Market
from nflpred.models.logistic import Logistic
from nflpred.models.margin import Margin


def test_market_removes_the_vig():
    lines = pl.DataFrame({"home_moneyline": [-110, -200, None], "away_moneyline": [-110, 170, 100]})
    p = Market().predict_proba(lines)
    assert p[0] == pytest.approx(0.5)
    assert p[1] == pytest.approx((200 / 300) / (200 / 300 + 100 / 270))
    assert np.isnan(p[2])


@pytest.mark.parametrize("kind", [Logistic, Margin])
def test_equal_teams_on_neutral_field_are_even(league, kind):
    model = kind().fit(build(*league))
    even = pl.DataFrame({c: [0.0] for c in FOOTBALL_COLUMNS})
    assert model.predict_proba(even)[0] == pytest.approx(0.5)


def test_margin_converts_with_the_spread_of_its_own_misses(league):
    features = build(*league)
    model = Margin().fit(features)
    done = features.filter(pl.col("result").is_not_null())
    misses = done["result"].to_numpy() - model.predict_margin(done)
    assert model.sigma == pytest.approx(misses.std(), rel=0.2)
    game = features.head(1)
    model.sigma = abs(model.predict_margin(game)[0])  # so this prediction is one sigma from even
    p = model.predict_proba(game)[0]
    assert max(p, 1 - p) == pytest.approx(0.8413, abs=1e-4)
    assert (p > 0.5) == (model.predict_margin(game)[0] > 0)


def test_contributions_sum_to_the_prediction(league):
    features = build(*league)
    model = Logistic().fit(features)
    odds = np.array([sum(c.values()) for c in model.contributions(features)])
    assert 1 / (1 + np.exp(-odds)) == pytest.approx(model.predict_proba(features), abs=1e-3)


def test_metrics():
    p, won = np.array([0.8, 0.4]), np.array([True, True])
    s = metrics.summary(p, won)
    assert s["log_loss"] == pytest.approx(-(np.log(0.8) + np.log(0.4)) / 2)
    assert s["brier"] == pytest.approx((0.04 + 0.36) / 2)
    assert s["accuracy"] == 0.5


def test_schedule_normalisation():
    raw = pl.DataFrame({
        "game_id": ["a", "b"], "season": [2016, 2016], "week": [1, 12],
        "home_team": ["SD", "KC"], "away_team": ["OAK", "STL"],
        "gameday": ["2016-09-11", "2016-11-27"], "gametime": ["13:00", "13:00"],
    })  # fmt: skip
    out = normalise_schedules(raw)
    assert out["home_team"].to_list() == ["LAC", "KC"]
    assert out["away_team"].to_list() == ["LV", "LA"]
    assert [k.hour for k in out["kickoff"]] == [17, 18]  # daylight time, then standard time

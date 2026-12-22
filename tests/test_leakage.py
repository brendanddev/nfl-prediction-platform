import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nflpred.evaluation import walkforward
from nflpred.features import opponent, qb_rating
from nflpred.features.build import FAMILIES, FOOTBALL_COLUMNS, build
from nflpred.models.elo import Elo
from nflpred.models.logistic import Logistic
from nflpred.models.margin import Margin

CUT = (pl.col("season") == 2018) & (pl.col("week") >= 4)
KEYS = ["game_id", *FOOTBALL_COLUMNS]


def scrambled(games, plays):
    """Same league, but every result and play from 2018 week 4 on is different."""
    games = games.with_columns(
        pl.when(CUT & pl.col("result").is_not_null())
        .then(-3 * pl.col("result") - 40)
        .otherwise("result")
        .alias("result")
    )
    plays = plays.with_columns(
        pl.when(CUT).then(5 - 2 * pl.col(c)).otherwise(c).alias(c)
        for c in ("epa", "qb_epa", "success", "cpoe")
    )
    return games, plays


def up_to_cut(df):
    # Includes week 4 itself: its features must not see its own results.
    return df.filter((pl.col("season") < 2018) | (pl.col("week") <= 4))


def test_future_results_do_not_change_earlier_features(league):
    every = [
        *FAMILIES,
        opponent,
        qb_rating,
    ]  # trial features too, whether or not the model uses them
    before, after = build(*league, every), build(*scrambled(*league), every)
    names = [c for c in before.columns if c not in league[0].columns] + ["game_id"]
    assert_frame_equal(
        up_to_cut(before).select(names), up_to_cut(after).select(names), check_exact=True
    )


def test_past_results_do_change_later_features(league):
    """Otherwise the test above could pass because nothing ever changes."""
    before, after = build(*league), build(*scrambled(*league))
    later = (pl.col("season") == 2018) & (pl.col("week") > 4)
    assert not before.filter(later).select(KEYS).equals(after.filter(later).select(KEYS))


@pytest.mark.parametrize("model", [Logistic, Margin, Elo])
def test_future_results_do_not_change_earlier_predictions(league, model):
    a = walkforward.run(build(*league), [model()], [2018])
    b = walkforward.run(build(*scrambled(*league)), [model()], [2018])
    a, b = (up_to_cut(x).select("game_id", f"p_{model().name}") for x in (a, b))
    assert_frame_equal(a, b, check_exact=True)
    assert a.height == 12


@pytest.mark.parametrize("family", [opponent, qb_rating])
def test_past_results_do_change_trial_features(league, family):
    before, after = (build(*x, [family]) for x in (league, scrambled(*league)))
    later = (pl.col("season") == 2018) & (pl.col("week") > 4)
    cols = ["game_id", *family.COLUMNS]
    assert not before.filter(later).select(cols).equals(after.filter(later).select(cols))


def test_football_only_ignores_the_market(league):
    games, plays = league
    moved = games.with_columns(
        home_moneyline=pl.lit(900), away_moneyline=pl.lit(-1500), spread_line=pl.lit(-20.0)
    )
    assert_frame_equal(build(games, plays).select(KEYS), build(moved, plays).select(KEYS))
    assert not [c for c in FOOTBALL_COLUMNS if "line" in c or "spread" in c or "market" in c]


def test_holdout_is_refused_by_default(league):
    with pytest.raises(ValueError, match="held out"):
        walkforward.run(build(*league), [Elo()], [2025])

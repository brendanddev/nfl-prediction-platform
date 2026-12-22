import polars as pl
import pytest

from nflpred.features import qb_rating


def test_rating_is_the_shrunk_average_and_skips_throws_without_cpoe():
    games = pl.DataFrame({
        "game_id": ["1", "2"], "season": [2020, 2020], "week": [1, 2],
        "home_qb_id": ["A", "A"], "away_qb_id": ["B", "NEW"], "result": [3, None],
    })  # fmt: skip
    plays = pl.DataFrame({
        "game_id": ["1"] * 40, "id": ["A"] * 40, "qb_dropback": [1.0] * 40,
        "qb_epa": [0.5] * 40, "cpoe": [10.0] * 30 + [None] * 10,
    })  # fmt: skip
    first, second = qb_rating.build(games, plays).sort("game_id").iter_rows(named=True)
    # Nobody has played yet, so both start at the prior.
    assert first["qbr_epa_diff"] == first["qbr_cpoe_diff"] == 0
    assert second["home_qbr_epa"] == pytest.approx((40 * 0.5 + 260 * -0.12) / 300)
    assert second["home_qbr_cpoe"] == pytest.approx((30 * 10 + 285 * -1.8) / 315)
    assert (second["away_qbr_epa"], second["away_qbr_cpoe"]) == pytest.approx((-0.12, -1.8))

"""Baselines sharing the model interface: fit(games), predict_proba(games) -> P(home win)."""

import numpy as np
import polars as pl


class HomeAlways:
    """Always picks the home team, at the home win rate seen so far."""

    name, version, track = "home", "1", "baseline"

    def fit(self, games: pl.DataFrame) -> "HomeAlways":
        self.rate = games.filter(pl.col("result") != 0).select((pl.col("result") > 0).mean()).item()
        return self

    def predict_proba(self, games: pl.DataFrame) -> np.ndarray:
        return np.full(games.height, self.rate)


def implied(moneyline: pl.Expr) -> pl.Expr:
    """Win probability implied by an American moneyline, vig included."""
    line = moneyline.cast(pl.Float64)
    return pl.when(line < 0).then(-line / (100 - line)).otherwise(100 / (100 + line))


def market_probability() -> pl.Expr:
    """P(home win) with the vig removed proportionally."""
    home, away = implied(pl.col("home_moneyline")), implied(pl.col("away_moneyline"))
    return home / (home + away)


class Market:
    """The betting market. On completed games these are closing lines."""

    name, version, track = "market", "1", "market"

    def fit(self, games: pl.DataFrame) -> "Market":
        return self

    def predict_proba(self, games: pl.DataFrame) -> np.ndarray:
        return games.select(market_probability().fill_null(float("nan")).alias("p"))["p"].to_numpy()

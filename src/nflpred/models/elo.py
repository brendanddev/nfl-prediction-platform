"""Elo with margin of victory. Constants are conventional published values, not tuned here."""

import math

import numpy as np
import polars as pl

K = 20
HOME_ADVANTAGE = 48
MEAN = 1500
SEASON_REGRESSION = 1 / 3


class Elo:
    name, version, track = "elo", "1", "football_only"

    def fit(self, games: pl.DataFrame) -> "Elo":
        self.ratings: dict[str, float] = {}
        self.season = None
        cols = ["season", "home_team", "away_team", "location", "result"]
        for season, home, away, location, result in (
            games.filter(pl.col("result").is_not_null())
            .sort("season", "week", "kickoff", "game_id")
            .select(cols)
            .iter_rows()
        ):
            if self.season is not None and season != self.season:
                self.ratings = {t: self._regress(r) for t, r in self.ratings.items()}
            self.season = season
            edge = self._edge(self.ratings, home, away, location)
            expected = _expected(edge)
            actual = 1.0 if result > 0 else 0.0 if result < 0 else 0.5
            winner_edge = edge if result > 0 else -edge if result < 0 else 0
            multiplier = math.log(max(abs(result), 1) + 1) * 2.2 / (winner_edge * 0.001 + 2.2)
            shift = K * multiplier * (actual - expected)
            self.ratings[home] = self.ratings.get(home, MEAN) + shift
            self.ratings[away] = self.ratings.get(away, MEAN) - shift
        return self

    def predict_proba(self, games: pl.DataFrame) -> np.ndarray:
        regressed = {t: self._regress(r) for t, r in self.ratings.items()}
        out = []
        for season, home, away, location in games.select(
            "season", "home_team", "away_team", "location"
        ).iter_rows():
            ratings = self.ratings if season == self.season else regressed
            out.append(_expected(self._edge(ratings, home, away, location)))
        return np.array(out)

    @staticmethod
    def _regress(rating: float) -> float:
        return MEAN + (rating - MEAN) * (1 - SEASON_REGRESSION)

    @staticmethod
    def _edge(ratings: dict, home: str, away: str, location: str) -> float:
        bonus = HOME_ADVANTAGE if location == "Home" else 0
        return ratings.get(home, MEAN) - ratings.get(away, MEAN) + bonus


def _expected(edge: float) -> float:
    return 1 / (1 + 10 ** (-edge / 400))

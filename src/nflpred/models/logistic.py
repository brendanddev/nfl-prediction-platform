"""Logistic regression on football features only. No betting lines."""

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from nflpred.features.build import FOOTBALL_COLUMNS

ALPHA = 10  # L2 strength, set in advance rather than tuned on the backtest
FIRST_TRAINING_SEASON = 2016  # 2015 has no prior season behind its ratings


class Logistic:
    # 1.1: same inputs as 1, with wrong starters of finished games corrected.
    version, track = "1.1", "football_only"

    def __init__(self, columns: list[str] = FOOTBALL_COLUMNS, name: str = "logistic"):
        self.columns, self.name = columns, name

    def fit(self, games: pl.DataFrame) -> "Logistic":
        train = games.filter(
            (pl.col("season") >= FIRST_TRAINING_SEASON)
            & pl.col("result").is_not_null()
            & (pl.col("result") != 0)
        )
        x = train.select(self.columns).to_numpy().astype(float)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        # Every input is home minus away or home-field, so with no intercept and no centring
        # two equal teams on a neutral field come out at exactly 50%.
        self.model = LogisticRegression(alpha=ALPHA, fit_intercept=False, max_iter=1000)
        self.model.fit(x / self.scale, (train["result"] > 0).to_numpy())
        return self

    def predict_proba(self, games: pl.DataFrame) -> np.ndarray:
        x = games.select(self.columns).to_numpy().astype(float)
        return self.model.predict_proba(x / self.scale)[:, 1]

    def contributions(self, games: pl.DataFrame) -> list[dict[str, float]]:
        """Log-odds each feature adds toward the home team. They sum to the prediction."""
        x = games.select(self.columns).to_numpy().astype(float) / self.scale
        return [
            {c: round(float(v), 4) for c, v in zip(self.columns, row, strict=True)}
            for row in x * self.model.coef_[0]
        ]

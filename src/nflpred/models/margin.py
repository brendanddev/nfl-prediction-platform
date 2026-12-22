"""Predicts the home margin by ridge regression, then converts it to a win probability.

P(home win) = Phi(predicted margin / sigma), where sigma is the residual standard deviation on the
training games. The backtest refits both every week, so neither sees the week it predicts.
"""

import numpy as np
import polars as pl
from scipy.stats import norm
from sklearn.linear_model import Ridge

from nflpred.features.build import FOOTBALL_COLUMNS
from nflpred.models import logistic

# The logistic model's penalty on this scale, not a new choice. Its coefficients have prior
# variance 1/ALPHA; a logit is about 1.7 probits and a probit is sigma points, so the matching
# ridge penalty, sigma^2 / prior variance, is ALPHA * 1.7^2 whatever sigma is.
ALPHA = logistic.ALPHA * 1.7**2


class Margin:
    version, track = "1", "football_only"

    def __init__(self, columns: list[str] = FOOTBALL_COLUMNS, name: str = "margin"):
        self.columns, self.name = columns, name

    def fit(self, games: pl.DataFrame) -> "Margin":
        train = games.filter(
            (pl.col("season") >= logistic.FIRST_TRAINING_SEASON) & pl.col("result").is_not_null()
        )
        x = train.select(self.columns).to_numpy().astype(float)
        margin = train["result"].to_numpy().astype(float)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        self.model = Ridge(alpha=ALPHA, fit_intercept=False).fit(x / self.scale, margin)
        misses = margin - self.model.predict(x / self.scale)
        self.sigma = float(np.sqrt((misses**2).sum() / (len(margin) - len(self.columns))))
        return self

    def predict_margin(self, games: pl.DataFrame) -> np.ndarray:
        x = games.select(self.columns).to_numpy().astype(float)
        return self.model.predict(x / self.scale)

    def predict_proba(self, games: pl.DataFrame) -> np.ndarray:
        return norm.cdf(self.predict_margin(games) / self.sigma)

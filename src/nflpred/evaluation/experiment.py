"""Phase 3 trials: one candidate feature or model against the current model on 2018-2024."""

import polars as pl

from nflpred.config import BACKTEST_SEASONS
from nflpred.data import nflverse
from nflpred.evaluation import metrics, walkforward
from nflpred.features import opponent, qb_rating
from nflpred.features.build import FAMILIES, FOOTBALL_COLUMNS, build
from nflpred.features.injuries import Injuries
from nflpred.models.baselines import Market
from nflpred.models.logistic import Logistic
from nflpred.models.margin import Margin

MIN_SEASONS_BETTER = 5  # of 7, and the overall 95% interval must exclude zero

# name -> (makes the extra feature family, {current input: its replacements}, inputs added)
CANDIDATES = {
    "opponent-epa": (
        lambda: opponent,
        {c.removeprefix("adj_"): [c] for c in opponent.COLUMNS},
        [],
    ),
    "qb-rating": (lambda: qb_rating, {"qb_epa_diff": qb_rating.COLUMNS}, []),
    "injuries": (
        lambda: Injuries(nflverse.load_injury_history(), nflverse.load_snap_history()),
        {},
        Injuries.COLUMNS,
    ),
}

# Trials of a different model on the current inputs.
MODELS = {"margin": Margin}


def _candidate(name: str) -> tuple[list, Logistic | Margin]:
    """The extra feature families a trial needs, and the model to score."""
    if name in MODELS:
        return [], MODELS[name](FOOTBALL_COLUMNS, name="candidate")
    if name not in CANDIDATES:
        raise ValueError(f"unknown experiment; choose from {', '.join([*CANDIDATES, *MODELS])}")
    make_family, swaps, added = CANDIDATES[name]
    if missing := set(swaps) - set(FOOTBALL_COLUMNS):
        raise ValueError(f"{sorted(missing)} are not inputs of the current model")
    columns = [new for c in FOOTBALL_COLUMNS for new in swaps.get(c, [c])] + added
    return [make_family()], Logistic(columns, name="candidate")


def compare(games: pl.DataFrame, plays: pl.DataFrame, name: str) -> dict:
    """Per-season and overall log loss, and whether the candidate meets the keep rule."""
    extra, candidate = _candidate(name)
    features = build(games, plays, [*FAMILIES, *extra])
    results = walkforward.run(features, [Market(), Logistic(), candidate], BACKTEST_SEASONS)
    results = results.filter((pl.col("result") != 0) & pl.col("p_market").is_not_nan())

    def row(label: str, df: pl.DataFrame) -> dict:
        won = (df["result"] > 0).to_numpy()
        out = {"season": label, "games": df.height}
        for m in ("market", "logistic", "candidate"):
            s = metrics.summary(df[f"p_{m}"].to_numpy(), won)
            out |= {f"{m}_{k}": s[k] for k in ("log_loss", "brier", "accuracy")}
        out["change"] = out["candidate_log_loss"] - out["logistic_log_loss"]
        return out

    seasons = [row(str(s), results.filter(season=s)) for s in BACKTEST_SEASONS]
    won = (results["result"] > 0).to_numpy()
    _, low, high = metrics.log_loss_gap(
        results["p_candidate"].to_numpy(), results["p_logistic"].to_numpy(), won
    )
    better = sum(s["change"] < 0 for s in seasons)
    return {
        "seasons": seasons,
        "overall": row("all", results),
        "interval": (low, high),
        "seasons_better": better,
        "keep": better >= MIN_SEASONS_BETTER and high < 0,
    }

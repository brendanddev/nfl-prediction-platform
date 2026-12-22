"""What the dashboard shows, computed from saved files only. No training, no downloads."""

from datetime import datetime

import numpy as np
import polars as pl

from nflpred.config import GAP_FLAG, PROCESSED, RAW
from nflpred.data.nflverse import (
    load_injuries,
    load_pbp,
    load_quarterback_depth,
    load_quarterbacks,
    read_manifest,
)
from nflpred.evaluation import metrics
from nflpred.features.strength import METRICS
from nflpred.models.baselines import market_probability
from nflpred.predict import ledger, starter_check

# Pass EPA and pass success largely measure one thing, so their pushes are shown as one factor.
FACTORS = {
    "passing offence": ["off_pass_epa_diff", "off_pass_success_diff"],
    "rushing offence": ["off_rush_epa_diff", "off_rush_success_diff"],
    "pass defence": ["def_pass_epa_diff", "def_pass_success_diff"],
    "run defence": ["def_rush_epa_diff", "def_rush_success_diff"],
    "quarterback": ["qb_epa_diff"],
    "quarterback change": ["qb_change_diff"],
    "rest": ["rest_diff"],
    "home field": ["home_field", "home_field_division"],
}

METRIC_LABELS = {
    "off_pass_epa": "Offence: EPA per pass play",
    "off_pass_success": "Offence: pass success rate",
    "off_rush_epa": "Offence: EPA per rush",
    "off_rush_success": "Offence: rush success rate",
    "def_pass_epa": "Defence: EPA allowed per pass play (lower is better)",
    "def_pass_success": "Defence: pass success allowed (lower is better)",
    "def_rush_epa": "Defence: EPA allowed per rush (lower is better)",
    "def_rush_success": "Defence: rush success allowed (lower is better)",
    "qb_epa": "Starting quarterback: EPA per dropback, shrunk",
}


def read(path) -> pl.DataFrame | None:
    return pl.read_parquet(path) if path.exists() else None


def factors(contributions: dict[str, float]) -> list[tuple[str, float]]:
    """Grouped log-odds pushes toward the home team, largest first."""
    grouped = [(name, sum(contributions[c] for c in cols)) for name, cols in FACTORS.items()]
    return sorted((f for f in grouped if abs(f[1]) >= 0.005), key=lambda f: -abs(f[1]))


def age(then: str | datetime | None, now: datetime) -> str:
    if then is None:
        return "unknown"
    then = datetime.fromisoformat(then) if isinstance(then, str) else then
    minutes = max(int((now - then).total_seconds() // 60), 0)
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 48 * 60:
        return f"{minutes // 60} h {minutes % 60} min"
    return f"{minutes // 1440} days"


def market_line(row: dict, current: dict | None, published: str | None, locked: bool) -> dict:
    """How far back we can date the line stored with a prediction.

    nflverse publishes no time per line, only for the whole file. If the newest file we hold
    still has the same moneylines, the line was current in that file. Otherwise it dates from
    the file the prediction used, which older ledger rows did not record.
    """
    same = current is not None and all(
        current[c] == row[c] for c in ("home_moneyline", "away_moneyline")
    )
    moved = current is not None and not same and not locked
    return {
        "file_time": published if same and not locked else row.get("line_published_at"),
        "fetched_at": row["line_fetched_at"],
        "moved_to": current["p_market"] if moved else None,
    }


def this_week(now: datetime) -> list[dict]:
    """The newest week in the ledger, one entry per game, ordered by kickoff."""
    rows = ledger.read(ledger.LEDGER)
    if not rows:
        return []
    newest = max((r["season"], r["week"]) for r in rows)
    rows = [r for r in rows if (r["season"], r["week"]) == newest]
    games = read(RAW / "schedules.parquet")
    current = {}
    if games is not None:
        current = {
            g["game_id"]: g
            for g in games.with_columns(p_market=market_probability()).iter_rows(named=True)
        }
    # Use the schedule's kickoff if the game moved after the prediction was made.
    kickoffs = {
        r["game_id"]: current[r["game_id"]]["kickoff"]
        if r["game_id"] in current
        else datetime.fromisoformat(r["kickoff"])
        for r in rows
    }
    published = read_manifest().get("schedules", {}).get("published_at")
    grades = {g["prediction_id"]: g for g in ledger.read(ledger.GRADES)}
    names = dict(load_quarterbacks().select("gsis_id", "display_name").iter_rows())
    chosen = {(r["game_id"], r["model"]): r for r in ledger.official(rows, kickoffs)}
    # Started games are final, so only upcoming ones are checked.
    starters = [
        (r[f"{s}_team"], r[f"{s}_qb_id"], r[f"{s}_qb_source"])
        for (game_id, model), r in chosen.items()
        if model == "logistic" and kickoffs[game_id] > now
        for s in ("home", "away")
    ]
    doubts = starter_check.check(
        starters, *newest, load_pbp(), load_quarterback_depth(), load_injuries(), names
    )
    out = []
    for (game_id, model), r in chosen.items():
        if model != "logistic":
            continue
        locked = kickoffs[game_id] <= now
        gap = None if r["p_market"] is None else r["p_home"] - r["p_market"]
        elo = chosen.get((game_id, "elo"))
        out.append({
            **r,
            # Early overrides stored an id where the name belongs. Ledger rows are never edited.
            **{f"{s}_qb_name": names.get(r[f"{s}_qb_id"], r[f"{s}_qb_name"])
               for s in ("home", "away") if r[f"{s}_qb_name"] == r[f"{s}_qb_id"]},
            "kickoff_time": kickoffs[game_id],
            "locked": locked,
            "gap": gap,
            "flagged": gap is not None and abs(gap) > GAP_FLAG,
            "p_elo": elo["p_home"] if elo else None,
            "factors": factors(r["contributions"]),
            "starter_doubts": {
                s: doubts[r[f"{s}_team"]] for s in ("away", "home") if r[f"{s}_team"] in doubts
            },
            "line": market_line(r, current.get(game_id), published, locked),
            "grade": grades.get(r["id"]),
        })  # fmt: skip
    return sorted(out, key=lambda g: (g["kickoff_time"], g["game_id"]))


def backtest_record() -> pl.DataFrame | None:
    """Long form: one row per game and model, ties and unpriced games removed."""
    df = read(PROCESSED / "backtest.parquet")
    if df is None:
        return None
    df = df.filter((pl.col("result") != 0) & pl.col("p_market").is_not_nan())
    return pl.concat(
        df.select("game_id", "season", "week", pl.lit(m).alias("model"),
                  pl.col(f"p_{m}").alias("p"), "p_market", (pl.col("result") > 0).alias("won"))
        for m in ("market", "logistic", "elo")
    )  # fmt: skip


def live_record() -> pl.DataFrame | None:
    """The same shape from graded ledger predictions, or None if there are none yet."""
    made = {r["id"]: r for r in ledger.read(ledger.LEDGER)}
    rows = []
    for g in ledger.read(ledger.GRADES):
        r = made[g["prediction_id"]]
        if g["outcome"] == "tie" or r["p_market"] is None:
            continue
        base = {k: r[k] for k in ("game_id", "season", "week", "p_market")}
        base["won"] = g["outcome"] == "home"
        rows.append({**base, "model": r["model"], "p": r["p_home"]})
        if r["model"] == "logistic":  # its market line stands for the game
            rows.append({**base, "model": "market", "p": r["p_market"]})
    if not rows:
        return None
    return pl.DataFrame(rows).select("game_id", "season", "week", "model", "p", "p_market", "won")


def scores(record: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """metrics.summary for each group."""
    return pl.DataFrame(
        dict(zip(by, key, strict=True))
        | metrics.summary(group["p"].to_numpy(), group["won"].to_numpy())
        for key, group in record.sort(by).group_by(by, maintain_order=True)
    )


def calibration(record: pl.DataFrame) -> pl.DataFrame:
    return pl.DataFrame(
        {"model": model} | c
        for (model,), g in record.group_by("model", maintain_order=True)
        for c in metrics.calibration(g["p"].to_numpy(), g["won"].to_numpy())
    )


def big_gap_evidence(record: pl.DataFrame, threshold: float = GAP_FLAG) -> dict | None:
    """How games went when the logistic model and the market were far apart."""
    df = record.filter(model="logistic")
    p, market, won = (df[c].to_numpy() for c in ("p", "p_market", "won"))
    big = np.abs(p - market) > threshold
    if not big.any():
        return None
    p, market, won = p[big], market[big], won[big]
    home = p > market  # the side the model rated higher than the market did
    gap, low, high = metrics.log_loss_gap(p, market, won)
    return {
        "games": int(big.sum()),
        "share": float(big.mean()),
        "model_said": float(np.where(home, p, 1 - p).mean()),
        "market_said": float(np.where(home, market, 1 - market).mean()),
        "happened": float((won == home).mean()),
        "model_log_loss": float(metrics.log_losses(p, won).mean()),
        "market_log_loss": float(metrics.log_losses(market, won).mean()),
        "log_loss_gap": gap,
        "gap_low": low,
        "gap_high": high,
    }


def team_ratings() -> pl.DataFrame | None:
    """Every team's pre-game ratings, one row per team and game."""
    df = read(PROCESSED / "features.parquet")
    if df is None:
        return None
    names = [*METRICS, "qb_epa"]
    sides = [
        df.select("game_id", "season", "week", "kickoff", "result",
                  pl.col(f"{side}_team").alias("team"), pl.col(f"{other}_team").alias("opponent"),
                  pl.col(f"{side}_qb_name").alias("qb"),
                  *(pl.col(f"{side}_{m}").alias(m) for m in names))
        for side, other in (("home", "away"), ("away", "home"))
    ]  # fmt: skip
    # Beyond the next game, ratings only repeat today's values.
    played = pl.col("result").is_not_null()
    out = pl.concat(sides).sort("kickoff")
    ahead = out.filter(~played).unique("team", keep="first", maintain_order=True)
    return pl.concat([out.filter(played), ahead]).sort("team", "kickoff")


def sources() -> list[dict]:
    """Manifest entries, with the play-by-play seasons kept separate."""
    order = {"schedules": 0, "injuries": 1, "depth_qb": 2}
    items = sorted(read_manifest().items(), key=lambda kv: kv[0], reverse=True)
    return [{"dataset": k, **v} for k, v in sorted(items, key=lambda kv: order.get(kv[0], 3))]

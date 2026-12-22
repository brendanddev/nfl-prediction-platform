"""Weekly run: predict the upcoming week, and grade finished games."""

import re
import subprocess
from datetime import datetime

import numpy as np
import polars as pl

from nflpred.config import PROCESSED, ROOT
from nflpred.data.validate import missing_pbp
from nflpred.evaluation.metrics import log_losses
from nflpred.features.build import FOOTBALL_COLUMNS, build
from nflpred.models.baselines import market_probability
from nflpred.models.elo import Elo
from nflpred.models.logistic import Logistic
from nflpred.predict import ledger


def known_quarterbacks(games: pl.DataFrame, roster: pl.DataFrame) -> dict[str, str]:
    """id -> name for every rostered quarterback and listed starter since 2015."""
    return dict(roster.select("gsis_id", "display_name").iter_rows()) | dict(
        pl.concat(
            games.select(pl.col(f"{s}_qb_id").alias("id"), pl.col(f"{s}_qb_name").alias("name"))
            for s in ("home", "away")
        ).drop_nulls().unique("id").iter_rows()
    )  # fmt: skip


def upcoming(games: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """Unplayed games of the first week that still has a kickoff ahead."""
    ahead = games.filter(pl.col("result").is_null() & (pl.col("kickoff") > now))
    if ahead.is_empty():
        return ahead
    first = ahead.sort("season", "week").row(0, named=True)
    return ahead.filter(season=first["season"], week=first["week"])


def resolve_quarterbacks(
    games: pl.DataFrame, week: pl.DataFrame, overrides: list[dict], names: dict[str, str]
) -> tuple[pl.DataFrame, dict[tuple[str, str], str]]:
    """Fill starters for `week`: manual override, else schedule, else the team's last starter.

    Returns the games with starters filled in, and where each (game_id, side) came from.
    """
    manual = {(o["game_id"], o["team"]): o for o in overrides}  # the latest one wins
    played = games.filter(pl.col("result").is_not_null()).sort("season", "week")
    last = {}
    for home, away, hq, aq in played.select(
        "home_team", "away_team", "home_qb_id", "away_qb_id"
    ).iter_rows():
        last.update({home: hq, away: aq})

    rows, sources = [], {}
    for g in week.iter_rows(named=True):
        fill = {"game_id": g["game_id"]}
        for side in ("home", "away"):
            team, qb, name = g[f"{side}_team"], g[f"{side}_qb_id"], g[f"{side}_qb_name"]
            source = "schedule"
            if o := manual.get((g["game_id"], team)):
                qb, source = o["qb_id"], "override"
                name = names.get(qb, o["qb_name"])
            elif qb is None:
                qb, source = last.get(team), "last_starter"
                name = names.get(qb)
            fill |= {f"new_{side}_qb_id": qb, f"new_{side}_qb_name": name}
            sources[g["game_id"], side] = source
        rows.append(fill)
    cols = [f"{s}_qb_{f}" for s in ("home", "away") for f in ("id", "name")]
    schema = {"game_id": pl.String, **{f"new_{c}": pl.String for c in cols}}
    filled = games.join(pl.DataFrame(rows, schema=schema), on="game_id", how="left").with_columns(
        pl.coalesce(f"new_{c}", c).alias(c) for c in cols
    )
    return filled.drop(f"new_{c}" for c in cols), sources


def _commit() -> str:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return done.stdout.strip()

    dirty = "-dirty" if git("status", "--porcelain", "--", "src") else ""
    return (git("rev-parse", "--short", "HEAD") or "unknown") + dirty


def predict(
    games: pl.DataFrame, plays: pl.DataFrame, schedule: dict, roster: pl.DataFrame
) -> tuple[list[dict], list[dict], list[str]]:
    """Predict the upcoming week into the ledger. Returns (all rows, rows added, warnings).

    `schedule` is the manifest entry of the schedules file, which dates the betting lines.
    """
    week = upcoming(games, ledger.utcnow())
    if week.is_empty():
        return [], [], ["no upcoming games in the schedule"]
    season, number = week["season"][0], week["week"][0]

    warnings = []
    if missing := missing_pbp(plays, games):
        warnings.append(f"no play-by-play yet for {missing}; those games are not in the features")
    earlier = games.filter(
        pl.col("result").is_null() & (pl.col("season") == season) & (pl.col("week") < number)
    )
    if earlier.height:
        warnings.append(f"{earlier.height} earlier game(s) this season have no result yet")

    filled, sources = resolve_quarterbacks(
        games, week, ledger.read(ledger.QB_OVERRIDES), known_quarterbacks(games, roster)
    )
    features = build(filled, plays)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    features.write_parquet(PROCESSED / "features.parquet")
    train = features.filter(pl.col("result").is_not_null())
    test = features.filter(pl.col("game_id").is_in(week["game_id"].to_list())).with_columns(
        market_probability().alias("p_market")
    )
    commit = _commit()
    rows = []
    for model in (Logistic(), Elo()):
        p = model.fit(train).predict_proba(test)
        contributions = (
            model.contributions(test) if hasattr(model, "contributions") else [None] * test.height
        )
        for g, prob, why in zip(test.iter_rows(named=True), p, contributions, strict=True):
            row = {
                "game_id": g["game_id"],
                "season": g["season"],
                "week": g["week"],
                "home_team": g["home_team"],
                "away_team": g["away_team"],
                "kickoff": g["kickoff"].isoformat(),
                "model": model.name,
                "model_version": model.version,
                "track": model.track,
                "code": commit,
                "p_home": round(float(prob), 4),
                "p_market": None if g["p_market"] is None else round(g["p_market"], 4),
                "home_moneyline": g["home_moneyline"],
                "away_moneyline": g["away_moneyline"],
                "spread_line": g["spread_line"],
                "line_published_at": schedule["published_at"],
                "line_fetched_at": schedule["fetched_at"],
                "games_missing_pbp": len(missing),
            }
            for side in ("home", "away"):
                row[f"{side}_qb_id"] = g[f"{side}_qb_id"]
                row[f"{side}_qb_name"] = g[f"{side}_qb_name"]
                row[f"{side}_qb_source"] = sources[g["game_id"], side]
            if why is not None:
                row["features"] = {c: round(float(g[c]), 4) for c in FOOTBALL_COLUMNS}
                row["contributions"] = why
            rows.append(row)
    return rows, ledger.add_predictions(rows), warnings


def _plain(name: str) -> str:
    """Lower case, without punctuation or a suffix, so "J.J. McCarthy" matches "jj mccarthy"."""
    words = re.sub(r"[^a-z ]", "", name.lower().replace("-", " ")).split()
    return " ".join(w for w in words if w not in {"jr", "sr", "ii", "iii", "iv"})


def find_quarterback(qb: str, team: str, names: dict[str, str], roster: pl.DataFrame) -> str:
    """The gsis id for a name or id. A shared name goes to the one last on this team."""
    if qb.startswith("00-"):
        return qb
    matches = [i for i, name in names.items() if _plain(name) == _plain(qb)]
    on_team = set(roster.filter(latest_team=team)["gsis_id"])
    if len(matches) > 1:
        matches = [i for i in matches if i in on_team] or matches
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"{qb!r} matches several players, pass one of these ids: {matches}")
    recent = roster.filter(latest_team=team, last_season=roster["last_season"].max())
    options = ", ".join(sorted(recent["display_name"])) or "none; run ingest"
    raise ValueError(f"no quarterback named {qb!r}. {team} quarterbacks: {options}")


def override_quarterback(
    games: pl.DataFrame, roster: pl.DataFrame, team: str, qb: str, note: str
) -> dict:
    """Record a manual starter for a team's upcoming game. `qb` is a name or a gsis id."""
    now = ledger.utcnow()
    game = upcoming(games, now).filter(
        (pl.col("home_team") == team) | (pl.col("away_team") == team)
    )
    if game.is_empty():
        raise ValueError(f"{team} has no game left to play in the upcoming week")
    names = known_quarterbacks(games, roster)
    qb_id = find_quarterback(qb, team, names, roster)
    row = {
        "recorded_at": now.isoformat(),
        "game_id": game["game_id"][0],
        "team": team,
        "qb_id": qb_id,
        "qb_name": names.get(qb_id, qb_id),
        "note": note,
    }
    ledger.append(ledger.QB_OVERRIDES, [row])
    return row


def grade(games: pl.DataFrame) -> list[dict]:
    """Append a grade for each finished game's official prediction that has none yet."""
    done = {g["game_id"]: g for g in games.filter(pl.col("result").is_not_null())
            .iter_rows(named=True)}  # fmt: skip
    graded = {(g["game_id"], g["model"]) for g in ledger.read(ledger.GRADES)}
    kickoffs = {i: g["kickoff"] for i, g in done.items()}
    rows = []
    for p in ledger.official(ledger.read(ledger.LEDGER), kickoffs):
        if (p["game_id"], p["model"]) in graded:
            continue
        g = done[p["game_id"]]
        row = {
            "prediction_id": p["id"],
            "game_id": p["game_id"],
            "model": p["model"],
            "graded_at": ledger.utcnow().isoformat(),
            "home_score": g["home_score"],
            "away_score": g["away_score"],
            "outcome": "home" if g["result"] > 0 else "away" if g["result"] < 0 else "tie",
        }
        for label, prob in (("model", p["p_home"]), ("market", p["p_market"])):
            scored = prob is not None and g["result"] != 0  # ties are recorded, not scored
            won = g["result"] > 0
            row[f"{label}_correct"] = (prob >= 0.5) == won if scored else None
            row[f"{label}_log_loss"] = (
                round(float(log_losses(np.array([prob]), np.array([won]))[0]), 5)
                if scored else None
            )  # fmt: skip
            row[f"{label}_brier"] = round((prob - won) ** 2, 5) if scored else None
        rows.append(row)
    ledger.append(ledger.GRADES, rows)
    return rows

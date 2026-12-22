"""Append-only prediction ledger.

JSON Lines, so an addition is one new line in git and any edit to an old one shows in the diff.
A new prediction before kickoff is added as another row; the last row made before kickoff is the
one that counts. Nothing here rewrites a row. Grades go in their own file.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from nflpred.config import PREDICTIONS

LEDGER = "ledger.jsonl"
GRADES = "grades.jsonl"
QB_OVERRIDES = "qb_overrides.jsonl"

# A rerun that changes none of these adds no row.
COMPARED = ["model_version", "p_home", "p_market", "home_qb_id", "away_qb_id", "kickoff"]


class LockedError(Exception):
    """The game has kicked off, so its predictions are final."""


def utcnow() -> datetime:
    return datetime.now(UTC)


def read(name: str, folder: Path | None = None) -> list[dict]:
    path = (folder or PREDICTIONS) / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(name: str, rows: list[dict], folder: Path | None = None) -> None:
    if not rows:
        return
    folder = folder or PREDICTIONS
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def add_predictions(rows: list[dict], folder: Path | None = None) -> list[dict]:
    """Stamp and append predictions; returns the rows added. All or nothing if any is locked."""
    now = utcnow()
    existing = read(LEDGER, folder)
    latest = {(r["game_id"], r["model"]): r for r in existing}
    added = []
    for row in rows:
        previous = latest.get((row["game_id"], row["model"]))
        if datetime.fromisoformat(row["kickoff"]) <= now:
            raise LockedError(f"{row['game_id']} kicked off at {row['kickoff']}")
        if previous and all(previous[c] == row[c] for c in COMPARED):
            continue
        added.append({"id": uuid.uuid4().hex[:12], "made_at": now.isoformat(), **row})
    append(LEDGER, added, folder)
    return added


def official(rows: list[dict], kickoffs: dict[str, datetime]) -> list[dict]:
    """The last prediction per game and model made before the actual kickoff."""
    best: dict[tuple, dict] = {}
    for r in rows:
        kickoff = kickoffs.get(r["game_id"])
        if kickoff and datetime.fromisoformat(r["made_at"]) < kickoff:
            best[r["game_id"], r["model"]] = r
    return list(best.values())

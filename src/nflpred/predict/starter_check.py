"""Reasons a listed starting quarterback may not play. Advice only: nothing here changes one."""

import polars as pl

AT_RISK = ["Out", "Doubtful", "Questionable"]
MIN_DROPBACKS = 3  # ignores a trick play or a single snap at the end


def check(
    starters: list[tuple[str, str | None, str]],
    season: int,
    week: int,
    plays: pl.DataFrame,
    depth: pl.DataFrame,
    injuries: pl.DataFrame,
    names: dict[str, str],
) -> dict[str, list[str]]:
    """team -> reasons, for (team, quarterback id, source) starters of an upcoming week.

    After a manual override only the injury report is checked: disagreeing with the depth chart
    or last week's starter is usually why the override was made.
    """
    dropbacks = (
        plays.filter(
            (pl.col("season") == season)
            & (pl.col("week") < week)
            & (pl.col("qb_dropback") == 1)
            & pl.col("id").is_in(list(names))
        )
        .group_by("week", "posteam", "id")
        .agg(pl.len().alias("n"), pl.col("play_id").max().alias("last_play"))
        .sort("last_play")
    )
    first_string = {
        team: (qb, seen)
        for team, qb, seen in depth.filter(rank=1).select("team", "gsis_id", "seen").iter_rows()
    }

    out = {}
    for team, qb, source in starters:
        reasons = []
        if source != "override":
            top, seen = first_string.get(team, (None, None))
            if top and top != qb:
                reasons.append(
                    f"{names.get(top, top)} is first on the depth chart ({seen:%b} {seen.day})"
                )
            recent = dropbacks.filter(posteam=team)
            if recent.height:
                last_week = recent["week"].max()
                recent = recent.filter(week=last_week)
                if qb not in recent["id"]:
                    who = " and ".join(names[i] for i in recent["id"])
                    reasons.append(f"did not play in week {last_week}; {who} did")
                else:
                    regular = recent.filter(pl.col("n") >= MIN_DROPBACKS)
                    if regular.height and (finisher := regular["id"][-1]) != qb:
                        reasons.append(f"{names[finisher]} finished the week {last_week} game")
        if status := _injury_status(injuries, season, week, team, qb):
            reasons.append(status)
        if reasons:
            out[team] = reasons
    return out


def _injury_status(
    injuries: pl.DataFrame, season: int, week: int, team: str, qb: str | None
) -> str | None:
    """Game status from this week's report, or last week's until this week's has statuses."""
    listed = injuries.filter(
        (pl.col("season") == season)
        & pl.col("week").is_between(week - 1, week)
        & (pl.col("team") == team)
        & pl.col("report_status").is_not_null()
    )
    if listed.is_empty() or qb is None:
        return None
    mine = listed.filter(week=listed["week"].max(), gsis_id=qb).filter(
        pl.col("report_status").is_in(AT_RISK)
    )
    if mine.is_empty():
        return None
    return f"{mine['report_status'][0]} on the week {mine['week'][0]} injury report"

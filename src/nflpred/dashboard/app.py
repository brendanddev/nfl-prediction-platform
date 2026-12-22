"""Streamlit dashboard. Run with `uv run nflpred dashboard`."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import altair as alt
import pandas  # noqa: F401  Altair loads it lazily, which breaks if two sessions start at once.
import polars as pl
import streamlit as st

from nflpred.config import GAP_FLAG
from nflpred.dashboard import views

EASTERN = ZoneInfo("America/New_York")
FEATURE_LABELS = views.METRIC_LABELS | {
    "qb_change": "Quarterback change",
    "rest": "Days of rest",
    "home_field": "Home field",
    "home_field_division": "Home field, extra for a division game",
}
MODEL_NAMES = {"market": "Market", "logistic": "Model", "elo": "Elo"}

dark = st.context.theme.type == "dark"
# Fixed colour per entity in every chart; both sets are validated for colour-blind separation.
COLOURS = dict(zip(
    ["Market", "Model", "Elo"],
    ["#338ced", "#e76624", "#00a888"] if dark else ["#257de0", "#f47230", "#00b894"],
    strict=True,
))  # fmt: skip
MUTED = "#9c9c9c" if dark else "#666666"
SURFACE = "#191919" if dark else "#ffffff"


def eastern(moment: str | datetime, fmt: str = "%a %b %-d, %-I:%M %p ET") -> str:
    moment = datetime.fromisoformat(moment) if isinstance(moment, str) else moment
    return moment.astimezone(EASTERN).strftime(fmt)


def stamp(moment: str | None) -> str:
    return eastern(moment, "%Y-%m-%d %H:%M ET") if moment else "not recorded"


def points(gap: float) -> str:
    return f"{gap * 100:.0f} points"


def evidence_text(e: dict) -> str:
    return (
        f"In the 2018-2024 backtest, the two were more than {points(GAP_FLAG)} apart in "
        f"**{e['games']} games** ({e['share']:.0%} of them). The side the model rated higher than "
        f"the market did was given {e['model_said']:.0%} by the model and {e['market_said']:.0%} "
        f"by the market. It won **{e['happened']:.0%}**. Log loss on those games: model "
        f"{e['model_log_loss']:.3f}, market {e['market_log_loss']:.3f} (lower is better; "
        f"difference {e['log_loss_gap']:+.3f}, 95% interval {e['gap_low']:+.3f} to "
        f"{e['gap_high']:+.3f})."
    )


def line_text(game: dict, now: datetime) -> str:
    line = game["line"]
    if game["p_market"] is None:
        return "No market line was available."
    if line["file_time"]:
        text = (
            f"Line from the file published {eastern(line['file_time'])}, "
            f"{views.age(line['file_time'], now)} ago. Quote time unknown."
        )
    else:
        text = (
            f"Quote time unknown, and the file's publish time was not recorded. "
            f"We fetched it {eastern(line['fetched_at'])}."
        )
    if line["moved_to"] is not None:
        text += f" **The line has since moved to {line['moved_to']:.1%}.** Run `nflpred predict`."
    return text


def page_week() -> None:
    now = datetime.now(UTC)
    games = views.this_week(now)
    st.title("This week")
    if not games:
        st.info("No predictions yet. Run `uv run nflpred predict`.")
        return
    flagged = [g for g in games if g["flagged"]]
    st.caption(f"{games[0]['season']} week {games[0]['week']}. All percentages are the home "
               "team's chance of winning.")  # fmt: skip

    record = views.backtest_record()
    evidence = views.big_gap_evidence(record) if record is not None else None
    a, b, c = st.columns(3)
    a.metric("Games", len(games))
    b.metric("Model likely wrong", len(flagged), help=f"Gap to the market over {points(GAP_FLAG)}")
    c.metric("Kicked off, prediction final", sum(g["locked"] for g in games))

    with st.container(border=True):
        st.markdown(f"**⚠ Model likely wrong: {len(flagged)} of {len(games)} games**")
        if evidence:
            st.markdown(evidence_text(evidence))
        else:
            st.markdown("Run `uv run nflpred backtest` to see the numbers behind this flag.")
        st.caption("The flag is about the probability: expect the market's number to be closer. It "
                   "does not say the picked team loses. The backtest compares with closing lines, "
                   "while a line taken days before kickoff is less settled.")  # fmt: skip
    st.caption(
        "**How old are the market numbers?** nflverse does not say when a line was quoted or by "
        "which bookmaker, only when it published the whole file, so the true age cannot be known. "
        "The time shown per game is the newest file known to contain that line. The quote is at "
        "least that old."
    )

    doubtful = [g for g in games if g["starter_doubts"]]
    if doubtful:
        st.caption(f"**Starters to check: {len(doubtful)} games.** Nothing is changed for you. If "
                   "a starter is wrong, run `nflpred override-qb TEAM \"Name\"`, then `predict`. "
                   "The check uses the last data fetched.")  # fmt: skip

    show = st.segmented_control("Show", ["All games", "Model likely wrong", "Check starter"],
                                default="All games", required=True)  # fmt: skip
    for g in {"Model likely wrong": flagged, "Check starter": doubtful}.get(show, games):
        with st.container(border=True):
            head, model, market, gap = st.columns([4, 1.3, 1.3, 1.3])
            home, away = g["home_team"], g["away_team"]
            title = f"**{away} @ {home}**"
            if g["flagged"]:
                title += "  :orange-badge[⚠ Model likely wrong]"
            if g["starter_doubts"]:
                title += "  :red-badge[⚠ Check starter]"
            if g["locked"]:
                title += "  :gray-badge[Final prediction]"
            head.markdown(title)
            quarterbacks = " vs ".join(
                f"{g[f'{s}_qb_name']}"
                + ("" if g[f"{s}_qb_source"] == "schedule" else f" ({g[f'{s}_qb_source']})")
                for s in ("away", "home")
            )
            head.caption(f"{eastern(g['kickoff_time'])} · {quarterbacks}")
            model.metric(f"Model, {home}", f"{g['p_home']:.0%}")
            market.metric(
                f"Market, {home}", "none" if g["p_market"] is None else f"{g['p_market']:.0%}"
            )
            gap.metric("Gap, points", "-" if g["gap"] is None else f"{g['gap'] * 100:+.1f}")
            for side, reasons in g["starter_doubts"].items():
                st.markdown(
                    f"⚠ **{g[f'{side}_team']} starter {g[f'{side}_qb_name']} may be wrong:** "
                    + "; ".join(reasons)
                )
            pick = home if g["p_home"] >= 0.5 else away
            pushes = "; ".join(
                f"{name} → {home if push > 0 else away} ({abs(push):.2f})"
                for name, push in g["factors"][:4]
            )
            st.markdown(f"Model picks **{pick}**. Top factors: {pushes}")
            if g["grade"]:
                grade = g["grade"]
                st.markdown(f"Result: {away} {grade['away_score']}, {home} {grade['home_score']}")
            st.caption(line_text(g, now))
    st.caption("Factor sizes are log-odds pushes toward the named team. All factors add up to the "
               "model's probability; 0.40 moves an even game to about 60%.")  # fmt: skip

    with st.expander("Table view"):
        st.dataframe(
            pl.DataFrame({
                "Game": [f"{g['away_team']} @ {g['home_team']}" for g in games],
                "Model": [g["p_home"] for g in games],
                "Market": [g["p_market"] for g in games],
                "Elo": [g["p_elo"] for g in games],
                "Gap": [g["gap"] for g in games],
                "Model likely wrong": [g["flagged"] for g in games],
            }),
            hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="percent")
                           for c in ("Model", "Market", "Elo", "Gap")},
        )  # fmt: skip


def colour() -> alt.Color:
    return alt.Color(
        "Forecast:N",
        scale=alt.Scale(domain=list(COLOURS), range=list(COLOURS.values())),
        legend=alt.Legend(orient="top", title=None),
    )


def loss_chart(table: pl.DataFrame, x: str) -> alt.Chart:
    base = alt.Chart(table).encode(
        x=alt.X(f"{x}:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("log_loss:Q", title="Log loss (lower is better)", scale=alt.Scale(zero=False),
                axis=alt.Axis(tickCount=5)),
        color=colour(),
        tooltip=[alt.Tooltip("Forecast:N"), alt.Tooltip(f"{x}:O"),
                 alt.Tooltip("log_loss:Q", format=".4f", title="Log loss"),
                 alt.Tooltip("accuracy:Q", format=".1%", title="Accuracy"),
                 alt.Tooltip("games:Q", title="Games")],
    )  # fmt: skip
    return base.mark_line(strokeWidth=2) + base.mark_circle(size=70, opacity=1)


def calibration_chart(table: pl.DataFrame) -> alt.Chart:
    axis = alt.Scale(domain=[0, 1])
    base = alt.Chart(table).encode(
        x=alt.X("predicted:Q", scale=axis, axis=alt.Axis(format="%", tickCount=5),
                title="Predicted chance of a home win"),
        y=alt.Y("actual:Q", scale=axis, axis=alt.Axis(format="%", tickCount=5),
                title="How often the home team won"),
        color=colour(),
        tooltip=[alt.Tooltip("Forecast:N"), alt.Tooltip("n:Q", title="Games"),
                 alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%")],
    )  # fmt: skip
    perfect = (
        alt.Chart(pl.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(color=MUTED, strokeWidth=1, strokeDash=[4, 4])
        .encode(x="x:Q", y="y:Q")
    )
    points = base.mark_circle(opacity=1, stroke=SURFACE, strokeWidth=2).encode(
        size=alt.Size("n:Q", legend=None, scale=alt.Scale(range=[70, 400]))
    )
    return perfect + base.mark_line(strokeWidth=2) + points


def named(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("model").replace(MODEL_NAMES).alias("Forecast"))


def page_record() -> None:
    st.title("Track record")
    live, backtest = views.live_record(), views.backtest_record()
    options = ["Live ledger", "Backtest 2018-2024"]
    source = st.segmented_control(
        "Source", options, default=options[0 if live is not None else 1], required=True
    )
    record = live if source == options[0] else backtest
    if record is None:
        if source == options[0]:
            waiting = len({r["game_id"] for r in views.ledger.read(views.ledger.LEDGER)})
            st.info(f"No graded games yet; {waiting} predicted. After they finish, run "
                    "`uv run nflpred grade`.")  # fmt: skip
        else:
            st.info("Run `uv run nflpred backtest` first.")
        return
    if source == options[0]:
        n = record["game_id"].n_unique()
        st.caption(f"Predictions locked before kickoff. {n} game(s) graded"
                   + ("; far too few to compare forecasts." if n < 200 else "."))  # fmt: skip
    else:
        st.caption("Walk-forward, against closing lines, with the actual starting quarterbacks "
                   "known. 2025 is held out and not shown.")  # fmt: skip
    seasons = record["season"].unique().sort().to_list()
    if len(seasons) > 1:
        chosen = st.multiselect("Seasons", seasons, default=seasons)
        record = record.filter(pl.col("season").is_in(chosen or seasons))

    st.dataframe(
        named(views.scores(record, ["model"])).select(
            "Forecast", pl.col("log_loss").alias("Log loss"), pl.col("brier").alias("Brier"),
            pl.col("accuracy").alias("Accuracy"), pl.col("calib_error").alias("Calibration error"),
            pl.col("games").alias("Games"),
        ).sort("Log loss"),
        hide_index=True,
        column_config={
            "Log loss": st.column_config.NumberColumn(format="%.4f"),
            "Brier": st.column_config.NumberColumn(format="%.4f"),
            "Accuracy": st.column_config.NumberColumn(format="percent"),
            "Calibration error": st.column_config.NumberColumn(format="%.3f"),
        },
    )  # fmt: skip

    by_season = named(views.scores(record, ["model", "season"]))
    by_week = named(views.scores(record, ["model", "week"]))
    bins = named(views.calibration(record))
    st.subheader("Log loss by season")
    st.altair_chart(loss_chart(by_season, "season"))
    st.subheader("Log loss by week of the season")
    st.caption("Weeks hold few games, especially in the playoffs (from week 18 or 19), so expect "
               "large swings that mean little.")  # fmt: skip
    st.altair_chart(loss_chart(by_week, "week"))
    st.subheader("Calibration")
    st.caption("On the dashed line, a forecast of 70% comes true 70% of the time. Bigger points "
               "hold more games.")  # fmt: skip
    left, _ = st.columns([2, 1])
    left.altair_chart(calibration_chart(bins))
    with st.expander("Table view"):
        for table in (by_season, by_week, bins):
            st.dataframe(table.drop("model"), hide_index=True)


def page_team() -> None:
    st.title("Team explorer")
    ratings = views.team_ratings()
    if ratings is None:
        st.info("Run `uv run nflpred features` first.")
        return
    a, b, c = st.columns([1, 3, 1])
    team = a.selectbox("Team", ratings["team"].unique().sort().to_list())
    label = b.selectbox("Rating", list(views.METRIC_LABELS.values()))
    metric = next(k for k, v in views.METRIC_LABELS.items() if v == label)
    season = c.selectbox("Season", ratings["season"].unique().sort(descending=True).to_list())

    in_season = ratings.filter(season=season)
    average = in_season.group_by("week").agg(pl.col(metric).mean().alias("value"))
    mine = in_season.filter(team=team).with_columns(pl.col(metric).alias("value"))
    st.subheader(f"{team}, {season}: {label}")
    st.caption("The rating going into each week, before that week's game. The dashed line is the "
               "league average.")  # fmt: skip
    y = alt.Y("value:Q", title=None, scale=alt.Scale(zero=False),
              axis=alt.Axis(tickCount=5))  # fmt: skip
    x = alt.X("week:O", title="Week", axis=alt.Axis(labelAngle=0))
    league = (
        alt.Chart(average)
        .mark_line(color=MUTED, strokeWidth=1.5, strokeDash=[4, 4])
        .encode(x=x, y=y, tooltip=["week:O", alt.Tooltip("value:Q", format=".3f",
                                                         title="League average")])
    )  # fmt: skip
    line = alt.Chart(mine).encode(
        x=x,
        y=y,
        tooltip=["week:O", "opponent:N", alt.Tooltip("qb:N", title="Quarterback"),
                 alt.Tooltip("value:Q", format=".3f", title=team)],
    )  # fmt: skip
    colour_value = COLOURS["Market"]
    st.altair_chart(
        league
        + line.mark_line(color=colour_value, strokeWidth=2)
        + line.mark_circle(color=colour_value, size=70, opacity=1)
    )
    with st.expander("Table view"):
        st.dataframe(mine.select("week", "opponent", "qb", *views.METRIC_LABELS), hide_index=True)

    games = [
        g for g in views.this_week(datetime.now(UTC)) if team in (g["home_team"], g["away_team"])
    ]
    st.subheader("What feeds this week's prediction")
    if not games:
        st.info(f"{team} has no prediction this week.")
        return
    g = games[0]
    home, away = g["home_team"], g["away_team"]
    st.markdown(f"**{away} @ {home}**: model {g['p_home']:.0%} for {home}")
    values = {r["team"]: r for r in ratings.filter(game_id=g["game_id"]).iter_rows(named=True)}
    rows, stale = [], False
    for feature, difference in g["features"].items():
        base = feature.removesuffix("_diff")
        h, w = (values.get(t, {}).get(base) for t in (home, away))
        if h is not None and w is not None and abs(h - w - difference) > 0.001:
            stale = True
        rows.append({
            "Feature": FEATURE_LABELS[base],
            home: h, away: w, "Value used by the model": difference,
            f"Push toward {home}": g["contributions"][feature],
        })  # fmt: skip
    st.dataframe(pl.DataFrame(rows, infer_schema_length=None), hide_index=True,
                 height="content")  # fmt: skip
    st.caption(
        "The last two columns are stored in the ledger with the prediction. For team ratings, "
        "the value is home minus away. A negative push favours the away team."
    )
    if stale:
        st.warning("Team ratings have been rebuilt since this prediction, so the team columns no "
                   "longer match the values it used.")  # fmt: skip


def page_sources() -> None:
    st.title("Data sources")
    now = datetime.now(UTC)
    entries = views.sources()
    if not entries:
        st.info("Run `uv run nflpred ingest` first.")
        return
    warned = [e for e in entries if e["warnings"]]
    for e in warned:
        st.warning(f"**{e['dataset']}**: " + "; ".join(e["warnings"]))
    if not warned:
        st.success("No validation warnings.")
    st.dataframe(
        pl.DataFrame({
            "Dataset": [e["dataset"] for e in entries],
            "Origin": [e["origin"] for e in entries],
            "Published by nflverse": [stamp(e.get("published_at")) for e in entries],
            "Last fetched": [stamp(e["fetched_at"]) for e in entries],
            "Fetched ago": [views.age(e["fetched_at"], now) for e in entries],
            "Rows": [e["rows"] for e in entries],
            "Latest week": [f"{e['latest_season']} wk {e['latest_week'] or '-'}" for e in entries],
            "Warnings": [len(e["warnings"]) for e in entries],
        }),
        hide_index=True,
        height="content",
    )  # fmt: skip
    st.caption("The schedule lists future games, so its latest week is the last one scheduled.")
    st.subheader("How fresh are the betting lines?")
    st.markdown(
        "- **Known:** when nflverse published the file. Measured over 400 updates from 18 to 22 "
        "December 2026, a new file came about every 20 minutes (longest gap 100 minutes), and 95% "
        "of them changed at least one line.\n"
        "- **Not known:** when each line was quoted, by which bookmaker, or whether an unchanged "
        "line was checked again. nflverse does not publish this.\n"
        "- Our copy only updates when `ingest`, `predict` or `grade` runs."
    )


if __name__ == "__main__":  # true under `streamlit run`
    st.set_page_config(page_title="NFL predictions", page_icon="🏈", layout="wide")
    st.navigation([
        st.Page(page_week, title="This week", default=True),
        st.Page(page_record, title="Track record", url_path="record"),
        st.Page(page_team, title="Team explorer", url_path="teams"),
        st.Page(page_sources, title="Data sources", url_path="sources"),
    ]).run()  # fmt: skip

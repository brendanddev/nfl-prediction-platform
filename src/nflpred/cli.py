"""Command line: ingest, features, backtest, predict, override-qb, grade, experiment,
dashboard."""

import argparse
import subprocess
import sys
from pathlib import Path

import polars as pl

from nflpred.config import BACKTEST_SEASONS, HOLDOUT_SEASON, PROCESSED, ROOT
from nflpred.data import nflverse


def cmd_ingest(args: argparse.Namespace) -> None:
    for name, e in nflverse.ingest(force=args.force).items():
        print(
            f"{name:<10} {e['rows']:>6} rows  to {e['latest_season']} wk {e['latest_week'] or '-'}"
        )
        for w in e["warnings"]:
            print(f"  warning: {w}")


def _features() -> pl.DataFrame:
    from nflpred.features.build import build

    out = build(nflverse.load_games(), nflverse.load_pbp())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.write_parquet(PROCESSED / "features.parquet")
    return out


def cmd_features(args: argparse.Namespace) -> None:
    out = _features()
    print(f"{out.height} games x {out.width} columns -> {PROCESSED / 'features.parquet'}")


def cmd_backtest(args: argparse.Namespace) -> None:
    from nflpred.evaluation import metrics, walkforward
    from nflpred.models.baselines import HomeAlways, Market
    from nflpred.models.elo import Elo
    from nflpred.models.logistic import Logistic

    seasons = [HOLDOUT_SEASON] if args.holdout else list(BACKTEST_SEASONS)
    models = [Market(), Logistic(), Elo(), HomeAlways()]
    results = walkforward.run(_features(), models, seasons, allow_holdout=args.holdout)
    name = "holdout" if args.holdout else "backtest"
    results.write_parquet(PROCESSED / f"{name}.parquet")

    # Score every model on exactly the same games.
    scored = results.filter((pl.col("result") != 0) & pl.col("p_market").is_not_nan())
    print(f"Closing-line walk-forward backtest, {seasons[0]}-{seasons[-1]}")
    print(f"{results.height} games, {scored.height} scored (ties excluded)\n")

    def table(df: pl.DataFrame, label: str) -> None:
        won = (df["result"] > 0).to_numpy()
        for m in models:
            s = metrics.summary(df[f"p_{m.name}"].to_numpy(), won)
            print(
                f"{label:<8}{m.name:<10}{s['games']:>6}{s['log_loss']:>10.4f}{s['brier']:>9.4f}"
                f"{s['accuracy']:>10.1%}{s['calib_error']:>13.3f}"
            )

    print(f"{'':<8}{'model':<10}{'games':>6}{'log loss':>10}{'brier':>9}{'accuracy':>10}"
          f"{'calib error':>13}")  # fmt: skip
    table(scored, "all")
    for season in seasons:
        table(scored.filter(season=season), str(season))

    won = (scored["result"] > 0).to_numpy()
    market = scored["p_market"].to_numpy()
    print("\nLog loss minus market (positive = worse), 95% bootstrap interval")
    for m in models[1:]:
        gap, low, high = metrics.log_loss_gap(scored[f"p_{m.name}"].to_numpy(), market, won)
        print(f"  {m.name:<10}{gap:+.4f}  [{low:+.4f}, {high:+.4f}]")
    print("\nCalibration of P(home win): logistic, then market")
    for m in ("logistic", "market"):
        for c in metrics.calibration(scored[f"p_{m}"].to_numpy(), won):
            print(f"  {m:<10}{c['bin']}  n={c['n']:<5}"
                  f"predicted {c['predicted']:.3f}  actual {c['actual']:.3f}")  # fmt: skip


def cmd_predict(args: argparse.Namespace) -> None:
    from nflpred.predict import starter_check
    from nflpred.predict.weekly import known_quarterbacks, predict

    entries = nflverse.ingest()  # always refresh, so the line and kickoff are current
    games, plays, roster = (
        nflverse.load_games(),
        nflverse.load_pbp(),
        nflverse.load_quarterbacks(),
    )
    rows, added, warnings = predict(games, plays, entries["schedules"], roster)
    for w in warnings:
        print(f"warning: {w}")
    if not rows:
        return
    elo = {r["game_id"]: r["p_home"] for r in rows if r["model"] == "elo"}
    print(f"{rows[0]['season']} week {rows[0]['week']}: P(home win)")
    print(f"{'game':<12}{'logistic':>9}{'market':>8}{'gap':>7}{'elo':>7}  quarterbacks")
    for r in (r for r in rows if r["model"] == "logistic"):
        market = r["p_market"]
        shown = f"{market:>8.1%}{r['p_home'] - market:>+7.1%}" if market else f"{'-':>8}{'-':>7}"
        qbs = " @ ".join(
            f"{r[f'{s}_qb_name']}" + ("" if (x := r[f"{s}_qb_source"]) == "schedule" else f" [{x}]")
            for s in ("away", "home")
        )
        print(f"{r['away_team'] + ' @ ' + r['home_team']:<12}{r['p_home']:>9.1%}{shown}"
              f"{elo[r['game_id']]:>7.1%}  {qbs}")  # fmt: skip
    names = known_quarterbacks(games, roster)
    used = {
        r[f"{s}_team"]: (r[f"{s}_qb_id"], r[f"{s}_qb_source"], r[f"{s}_qb_name"])
        for r in rows
        for s in ("home", "away")
    }
    doubts = starter_check.check(
        [(team, qb, source) for team, (qb, source, _) in used.items()],
        rows[0]["season"], rows[0]["week"],
        plays, nflverse.load_quarterback_depth(), nflverse.load_injuries(), names,
    )  # fmt: skip
    if doubts:
        print("\nSTARTERS TO CHECK (nothing was changed)")
        for team, reasons in sorted(doubts.items()):
            print(f"  {team:<4}{used[team][2]}: {'; '.join(reasons)}")
        print('  If one is wrong: nflpred override-qb TEAM "Name", then predict again')
    print(f"\n{len(added)} row(s) added to the ledger, {len(rows) - len(added)} unchanged")


def cmd_override_qb(args: argparse.Namespace) -> None:
    from nflpred.predict.weekly import override_quarterback

    row = override_quarterback(
        nflverse.load_games(), nflverse.load_quarterbacks(), args.team.upper(), args.qb, args.note
    )
    print(f"{row['game_id']}: {row['team']} starter set to {row['qb_name']}. Now run predict.")


def cmd_grade(args: argparse.Namespace) -> None:
    from nflpred.predict import ledger
    from nflpred.predict.weekly import grade

    nflverse.ingest()
    print(f"{len(grade(nflverse.load_games()))} prediction(s) newly graded")
    grades = ledger.read(ledger.GRADES)
    for model in sorted({g["model"] for g in grades}):
        mine = [g for g in grades if g["model"] == model]
        both = [g for g in mine if None not in (g["model_log_loss"], g["market_log_loss"])]
        if not both:
            continue
        print(f"{model}, {len(both)} game(s) also priced by the market")
        for who in ("model", "market"):
            ll, br, acc = (sum(g[f"{who}_{k}"] for g in both) / len(both)
                           for k in ("log_loss", "brier", "correct"))  # fmt: skip
            print(f"  {who:<7} log loss {ll:.4f}  brier {br:.4f}  accuracy {acc:.1%}")


def cmd_experiment(args: argparse.Namespace) -> None:
    from nflpred.evaluation.experiment import MIN_SEASONS_BETTER, compare

    r = compare(nflverse.load_games(), nflverse.load_pbp(), args.name)
    print(f"{args.name} against the current model, walk-forward log loss (lower is better)\n")
    print(f"{'season':<8}{'games':>6}{'market':>9}{'current':>9}{'new':>9}{'change':>10}")
    for s in [*r["seasons"], r["overall"]]:
        print(f"{s['season']:<8}{s['games']:>6}{s['market_log_loss']:>9.4f}"
              f"{s['logistic_log_loss']:>9.4f}{s['candidate_log_loss']:>9.4f}"
              f"{s['change']:>+10.4f}")  # fmt: skip
    low, high = r["interval"]
    print(f"\nOverall change, 95% interval: [{low:+.4f}, {high:+.4f}]")
    for k in ("brier", "accuracy"):
        o = r["overall"]
        print(f"{k}: current {o[f'logistic_{k}']:.4f}, new {o[f'candidate_{k}']:.4f}")
    print(f"Better in {r['seasons_better']} of {len(r['seasons'])} seasons. "
          f"Rule: at least {MIN_SEASONS_BETTER}, and an interval below zero.")  # fmt: skip
    print("KEEP" if r["keep"] else "REJECT")


def cmd_dashboard(args: argparse.Namespace) -> None:
    app = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(prog="nflpred", description=__doc__)
    sub = parser.add_subparsers(required=True)

    def command(name: str, func, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text)
        p.set_defaults(func=func)
        return p

    command("ingest", cmd_ingest, "download and check data").add_argument(
        "--force", action="store_true", help="download completed seasons again too"
    )
    command("features", cmd_features, "build the feature table")
    command("backtest", cmd_backtest, "walk-forward backtest, 2018-2024").add_argument(
        "--holdout", action="store_true",
        help=f"score {HOLDOUT_SEASON} instead; only once the model choice is frozen",
    )  # fmt: skip
    command("predict", cmd_predict, "predict the upcoming week into the ledger")
    p = command("override-qb", cmd_override_qb, "set a starter for a team's upcoming game")
    p.add_argument("team")
    p.add_argument("qb", help="name or gsis id")
    p.add_argument("--note", default="", help="why, or where you read it")
    command("grade", cmd_grade, "grade finished games")
    p = command("experiment", cmd_experiment, "try a feature against the current model")
    p.add_argument("name", help="for example opponent-epa")
    command("dashboard", cmd_dashboard, "open the dashboard in a browser")

    args = parser.parse_args()
    try:
        args.func(args)
    except ValueError as e:
        parser.exit(1, f"error: {e}\n")

# NFL Prediction Platform

Predicts NFL game winners locally and measures itself against the betting market.

```
uv sync
uv run nflpred ingest       # schedules, play-by-play, injury snapshot (2015 to now)
uv run nflpred backtest     # walk-forward, 2018-2024, beside the closing line
uv run nflpred predict      # upcoming week -> data/predictions/ledger.jsonl
uv run nflpred grade        # score finished games -> data/predictions/grades.jsonl
uv run nflpred override-qb PHI "Joe Milton III" --note "source"   # then run predict again
uv run nflpred dashboard    # open the dashboard (reads saved files only)
uv run nflpred experiment opponent-epa  # try a feature; results in docs/experiments.md
uv run pytest && uv run ruff check
```

## Reading the numbers

- Backtests are closing-line: the market column is the final line, which nobody has days ahead.
- Quarterbacks come from the schedule's listed starter. In finished games, one who never took a
  dropback is replaced by whoever took the team's first (58 cases since 2015).
- `predict` and the dashboard list starters who may be wrong, with the reason: the depth chart,
  the last game, or the injury report. They never change one; use `override-qb`.
- A week's features use earlier weeks only.
- 2025 is held out. `backtest --holdout` scores it, once, after the model choice is frozen.
- The ledger is append-only. A rerun before kickoff adds a row, and the last row before kickoff
  is graded. Games that have kicked off are refused. Commit the ledger after each run: git
  history is what shows that rows were not edited later.
- `data/snapshots/` holds injury reports named by fetch time (UTC). They cannot be downloaded
  again, so they are tracked in git and never overwritten. A copy is saved only when the report
  has changed. Commit them with the ledger.
- nflverse does not say when a betting line was quoted, only when its file was published. The
  dashboard dates lines by that file.

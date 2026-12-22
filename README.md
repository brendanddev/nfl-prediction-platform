# NFL Prediction Platform

Predicts NFL game winners locally and measures itself against the betting market.

```
uv sync
uv run nflpred ingest       # schedules, play-by-play, injury snapshot (2015 to now)
uv run nflpred backtest     # walk-forward, 2018-2024, beside the closing line
uv run nflpred predict      # upcoming week -> data/predictions/ledger.jsonl
uv run nflpred grade        # score finished games -> data/predictions/grades.jsonl
uv run nflpred override-qb PHI "Joe Milton III" --note "source"   # then run predict again
uv run pytest && uv run ruff check
```

## Reading the numbers

- Backtests are closing-line: the market column is the final line, which nobody has days ahead.
- Backtests use the quarterback who actually started. Live predictions use the listed starter.
- A week's features use earlier weeks only.
- 2025 is held out. `backtest --holdout` scores it, once, after the model choice is frozen.
- The ledger is append-only. A rerun before kickoff adds a row, and the last row before kickoff
  is graded. Games that have kicked off are refused. Commit the ledger after each run: git
  history is what shows that rows were not edited later.
- `data/raw/snapshots/` holds timestamped injury reports that cannot be downloaded again. It is
  not in git, so back it up if you want to keep it.

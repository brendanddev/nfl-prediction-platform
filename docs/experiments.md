# Feature experiments

Each feature is tried alone against the current model: walk-forward log loss, 2018-2024, ties
excluded. 2025 is held out and never scored here. The rule, set before the first result: keep a
feature only if it is better in at least 5 of 7 seasons **and** the 95% bootstrap interval of the
overall change is below zero.

| Date | Experiment | Overall change | 95% interval | Seasons better | Decision |
|---|---|---|---|---|---|
| 2026-12-22 | Opponent-adjusted EPA (ridge) | +0.0004 | -0.0017 to +0.0024 | 4 of 7 | Rejected |

## Opponent-adjusted EPA (ridge)

`uv run nflpred experiment opponent-epa`, code in `src/nflpred/features/opponent.py`.

The four EPA inputs (pass and rush, offence and defence) were replaced by ratings from a weekly
ridge regression on offence, defence and home field. Success rates and all other inputs were left
alone. Decay, prior weight and carry-over were the current model's values, so nothing was tuned.

| Season | Games | Market | Current | New | Change |
|---|---|---|---|---|---|
| 2018 | 265 | 0.6135 | 0.6117 | 0.6161 | +0.0044 |
| 2019 | 266 | 0.6163 | 0.6513 | 0.6500 | -0.0013 |
| 2020 | 268 | 0.5900 | 0.6131 | 0.6189 | +0.0058 |
| 2021 | 284 | 0.6232 | 0.6460 | 0.6466 | +0.0006 |
| 2022 | 282 | 0.6050 | 0.6262 | 0.6238 | -0.0025 |
| 2023 | 285 | 0.6270 | 0.6424 | 0.6422 | -0.0002 |
| 2024 | 285 | 0.5892 | 0.6070 | 0.6034 | -0.0036 |
| All | 1935 | 0.6092 | 0.6283 | 0.6287 | +0.0004 |

Brier 0.2194 to 0.2196, accuracy 64.75% to 64.70%.

Check: 58 listed starters since 2015 never took a dropback (33 of them in 2024). Replacing them
with whoever took the first dropback gives the same overall change (+0.0004) and decision.

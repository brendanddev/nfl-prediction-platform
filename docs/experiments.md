# Feature experiments

Each feature or model is tried alone against the current model: walk-forward log loss, 2018-2024, ties
excluded. 2025 is held out and never scored here. The rule, set before the first result: keep a
feature only if it is better in at least 5 of 7 seasons **and** the 95% bootstrap interval of the
overall change is below zero.

| Date | Experiment | Overall change | 95% interval | Seasons better | Decision |
|---|---|---|---|---|---|
| 2026-12-22 | Opponent-adjusted EPA (ridge) | +0.0004 | -0.0017 to +0.0024 | 4 of 7 | Rejected |
| 2026-12-22 | QB rating with shrinkage (EPA and CPOE) | +0.0008 | -0.0001 to +0.0018 | 1 of 7 | Rejected |
| 2026-12-22 | Injuries weighted by snap share | -0.0003 | -0.0024 to +0.0019 | 4 of 7 | Rejected |
| 2026-12-22 | Margin model (ridge, same inputs) | -0.0028 | -0.0058 to +0.0001 | 4 of 7 | Rejected |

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

These numbers predate the starter correction below. Rerun after it: current 0.6286, new 0.6290,
the same +0.0004 change, interval, 4 of 7 seasons and decision.

Check: 58 listed starters since 2015 never took a dropback (33 of them in 2024). Replacing them
with whoever took the first dropback gives the same overall change (+0.0004) and decision.

## Data correction: starters who never played (2026-12-22, model version 1.1)

Not a feature trial. The schedule lists the wrong starting quarterback for 58 team-games since
2015: 4 in 2022, 33 in 2024, 7 in 2025 and 14 so far in 2026. For finished games where the listed
starter took no dropback, `src/nflpred/data/starters.py` now uses the quarterback who took the
team's first one. Snap counts agree with all 58 replacements. The downloaded file is left as is;
the fix is applied when games are loaded. 2025 was corrected but not scored.

It was made because the data was wrong, not to improve the score, so the keep rule does not apply.

| Logistic model, 2018-2024 | Before | After |
|---|---|---|
| Log loss | 0.6283 | 0.6286 |
| Brier | 0.2194 | 0.2195 |
| Accuracy | 64.8% | 64.8% |
| Calibration error | 0.029 | 0.031 |
| Log loss minus market | +0.0191 | +0.0194 |

Log loss by season: 2022 0.6262 to 0.6281, 2023 0.6424 to 0.6423, 2024 0.6070 to 0.6072. Earlier
seasons, Elo and the market do not change.

As before, the backtest assumes the starter was known before kickoff.

## QB rating with shrinkage (EPA and CPOE)

`uv run nflpred experiment qb-rating`, code in `src/nflpred/features/qb_rating.py`. Compared with
model 1.1, so starters are corrected.

The starter's EPA rating (`qb_epa_diff`) was replaced by two: EPA per dropback and CPOE (completion
percentage over expected), each shrunk toward the level of low-volume quarterbacks. The shrinkage
was measured on 2015-2017 only, before any scoring: 260 dropbacks toward -0.12 EPA, and 285 throws
toward -1.8 CPOE. The current model uses 150 toward -0.10. Recency and all other inputs were left
alone, and only this one version was tried.

| Season | Games | Market | Current | New | Change |
|---|---|---|---|---|---|
| 2018 | 265 | 0.6135 | 0.6117 | 0.6140 | +0.0023 |
| 2019 | 266 | 0.6163 | 0.6513 | 0.6545 | +0.0031 |
| 2020 | 268 | 0.5900 | 0.6131 | 0.6116 | -0.0015 |
| 2021 | 284 | 0.6232 | 0.6460 | 0.6465 | +0.0005 |
| 2022 | 282 | 0.6050 | 0.6281 | 0.6290 | +0.0009 |
| 2023 | 285 | 0.6270 | 0.6423 | 0.6423 | +0.0001 |
| 2024 | 285 | 0.5892 | 0.6072 | 0.6077 | +0.0005 |
| All | 1935 | 0.6092 | 0.6286 | 0.6294 | +0.0008 |

Brier 0.2195 to 0.2199, accuracy 64.75% to 64.70%.

Why it did not help: the new EPA rating is 0.995 correlated with the current one, so the different
shrinkage barely matters. CPOE gets a weight near zero once EPA is in the model.

## Injuries weighted by snap share

`uv run nflpred experiment injuries`, code in `src/nflpred/features/injuries.py`. Compared with
model 1.1.

Two inputs were added, home minus away: the share of offence and of defence snaps a team is missing.
Each listed player counts as chance of missing x prior snap share, summed and divided by 11.
Quarterbacks are left out. All settings were fixed before scoring, and only this version was tried.

- Chance of missing: Out 1.0, Doubtful 0.99, Questionable 0.30, measured on 2016-2017.
- Prior snap share: earlier team games only, with an 8-game half-life. Games missed count as zero, so
  a long absence fades, as it already does in the team ratings.
- Timing: only rows timestamped before kickoff. Of 18,355 status rows in 2018-2024, 18,341 were used.
  The rest were after kickoff, replaced by a later row, or for a cancelled game.
- In 16 games since 2016 at least one team had no confirmed report. Their injury inputs are zero.

| Season | Games | Market | Current | New | Change |
|---|---|---|---|---|---|
| 2018 | 265 | 0.6135 | 0.6117 | 0.6132 | +0.0014 |
| 2019 | 266 | 0.6163 | 0.6513 | 0.6550 | +0.0037 |
| 2020 | 268 | 0.5900 | 0.6131 | 0.6125 | -0.0006 |
| 2021 | 284 | 0.6232 | 0.6460 | 0.6461 | +0.0001 |
| 2022 | 282 | 0.6050 | 0.6281 | 0.6279 | -0.0001 |
| 2023 | 285 | 0.6270 | 0.6423 | 0.6421 | -0.0002 |
| 2024 | 285 | 0.5892 | 0.6072 | 0.6013 | -0.0059 |
| All | 1935 | 0.6092 | 0.6286 | 0.6283 | -0.0003 |

Brier 0.2195 to 0.2194, accuracy 64.75% to 64.60%. The gain comes from 2024: without it, the change is slightly worse than zero. The learned
weights have the expected sign: missing players lower a team's chances.

Not counted: players on injured reserve (they are not on these reports) and game-day inactives.

If this is ever revisited, 2025 and live use differ from this backtest. Files from 2025 on have no
timestamps, and nflverse says its source has none. A 2025 test would have to assume that statuses
came before kickoff, using a file published after the season, in which "Out" is about 40% more
common than the 2018-2024 average. 2025 reports were not used or scored here. Live, timing can only
be shown by our own snapshots, and game statuses appear a day or two before kickoff, so an early-week
prediction would not have them.

## Margin model (ridge, same inputs)

`uv run nflpred experiment margin`, code in `src/nflpred/models/margin.py`. Compared with model 1.1.

The logistic model was replaced by a ridge regression on the home margin, with the same 13 inputs,
the same training seasons and no intercept. All settings were fixed before scoring, and only this
version was tried.

- Conversion: P(home win) = Phi(predicted margin / sigma). Sigma is the residual standard deviation
  on the training games, refit every week, so it uses only games before the predicted week. It was
  12.7 points for the start of 2018 and 13.0 for the start of 2024.
- Penalty: 28.9, which is the logistic model's 10 converted to the margin scale.
- Margins are not capped, and ties train as zero.

| Season | Games | Market | Current | New | Change |
|---|---|---|---|---|---|
| 2018 | 265 | 0.6135 | 0.6117 | 0.6118 | +0.0000 |
| 2019 | 266 | 0.6163 | 0.6513 | 0.6372 | -0.0141 |
| 2020 | 268 | 0.5900 | 0.6131 | 0.6114 | -0.0017 |
| 2021 | 284 | 0.6232 | 0.6460 | 0.6399 | -0.0061 |
| 2022 | 282 | 0.6050 | 0.6281 | 0.6306 | +0.0025 |
| 2023 | 285 | 0.6270 | 0.6423 | 0.6397 | -0.0026 |
| 2024 | 285 | 0.5892 | 0.6072 | 0.6089 | +0.0016 |
| All | 1935 | 0.6092 | 0.6286 | 0.6258 | -0.0028 |

Brier 0.2195 to 0.2182, accuracy 64.75% to 65.68%.

The closest trial so far, but it misses both parts of the rule. About 70% of the gain comes from
2019; over the other six seasons the change is about -0.001. Its probabilities are 0.98 to 0.99
correlated with the current model's and sit slightly closer to 50%.

## Phase 3 closed (2026-12-22)

Four trials, none kept. The live model stays at logistic 1.1. Repeated trials on the same seven
seasons make a lucky pass more likely, so a new trial needs a new reason, not a variation on these.

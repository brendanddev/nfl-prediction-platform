"""Joins the feature families. Each has COLUMNS (model inputs) and build(games, plays)."""

import polars as pl

from nflpred.features import quarterback, situation, strength

FAMILIES = [strength, quarterback, situation]
FOOTBALL_COLUMNS = [c for family in FAMILIES for c in family.COLUMNS]


def build(games: pl.DataFrame, plays: pl.DataFrame, families: list = FAMILIES) -> pl.DataFrame:
    """Every game with its pre-game features, one row per game."""
    out = games
    for family in families:
        out = out.join(family.build(games, plays), on="game_id", how="left", validate="1:1")
    return out.sort("season", "week", "kickoff", "game_id")

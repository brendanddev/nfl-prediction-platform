"""Scores for home-win probabilities. Ties must be removed first."""

import numpy as np


def log_losses(p: np.ndarray, won: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.where(won, np.log(p), np.log(1 - p))


def calibration(p: np.ndarray, won: np.ndarray, bins: int = 10) -> list[dict]:
    which = np.minimum((p * bins).astype(int), bins - 1)
    return [
        {"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()),
         "predicted": float(p[m].mean()), "actual": float(won[m].mean())}
        for b in range(bins) if (m := which == b).any()
    ]  # fmt: skip


def summary(p: np.ndarray, won: np.ndarray) -> dict:
    gaps = [c["n"] * abs(c["predicted"] - c["actual"]) for c in calibration(p, won)]
    return {
        "games": len(p),
        "log_loss": float(log_losses(p, won).mean()),
        "brier": float(((p - won) ** 2).mean()),
        "accuracy": float(((p >= 0.5) == won).mean()),
        "calib_error": sum(gaps) / len(p),
    }


def log_loss_gap(p: np.ndarray, other: np.ndarray, won: np.ndarray) -> tuple[float, float, float]:
    """Mean log loss of p minus other on the same games, with a 95% bootstrap interval."""
    d = log_losses(p, won) - log_losses(other, won)
    draws = np.random.default_rng(0).choice(d, size=(4000, len(d))).mean(axis=1)
    return float(d.mean()), *(float(q) for q in np.quantile(draws, [0.025, 0.975]))

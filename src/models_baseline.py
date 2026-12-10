"""Naive-family benchmarks. Each takes the sales history (n_items, T) and returns (n_items, 28)."""
from __future__ import annotations

import numpy as np

from common import H


def naive(hist: np.ndarray) -> np.ndarray:
    return np.repeat(hist[:, -1:], H, axis=1)


def seasonal_naive(hist: np.ndarray, m: int = 7) -> np.ndarray:
    return np.tile(hist[:, -m:], (1, H // m + 1))[:, :H]


def moving_average(hist: np.ndarray, window: int = 28) -> np.ndarray:
    return np.repeat(hist[:, -window:].mean(axis=1, keepdims=True), H, axis=1)


def seasonal_average(hist: np.ndarray, weeks: int) -> np.ndarray:
    """Mean of the same weekday over the last `weeks` weeks."""
    last = hist[:, -7 * weeks:].reshape(hist.shape[0], weeks, 7).mean(axis=1)
    return np.tile(last, (1, H // 7 + 1))[:, :H]


BASELINES = {
    "Naive": naive,
    "SNaive7": seasonal_naive,
    "MA28": moving_average,
    "SWA4": lambda h: seasonal_average(h, 4),
    "SWA8": lambda h: seasonal_average(h, 8),
}


def run_baselines(Y: np.ndarray, T: int) -> dict[str, np.ndarray]:
    hist = np.nan_to_num(Y[:, :T])
    return {name: fn(hist) for name, fn in BASELINES.items()}

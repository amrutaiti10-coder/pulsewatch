"""Synthetic server-metric generator (15-minute resolution) with labelled, typed anomalies.

Normal behaviour: daily cycle + quieter weekends + slow trend + noise that grows with load.
Anomalies: spike, outage (drop to ~0), level shift, variance burst.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PER_DAY = 96
ANOMALY_TYPES = ["spike", "outage", "level_shift", "variance_burst"]


def generate(days: int = 60, train_days: int = 30, n_anomalies: int = 24, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * PER_DAY
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    slot = np.arange(n) % PER_DAY
    daily = 100 + 40 * np.sin(2 * np.pi * (slot - 24) / PER_DAY) + 12 * np.sin(4 * np.pi * slot / PER_DAY)
    weekend = (idx.dayofweek >= 5).astype(float)
    base = daily * (1 - 0.25 * weekend) + np.linspace(0, 8, n)
    noise = rng.normal(0, 1, n) * (2.5 + 0.03 * base)
    value = base + noise
    label = np.zeros(n, dtype=int)
    kind = np.array([""] * n, dtype=object)

    start_free = train_days * PER_DAY + 40  # keep the training period clean
    spots = np.sort(rng.choice(np.arange(start_free, n - 120, 110), size=min(n_anomalies, (n - 120 - start_free) // 110), replace=False))
    for i, s in enumerate(spots):
        t = ANOMALY_TYPES[i % len(ANOMALY_TYPES)]
        if t == "spike":
            L = int(rng.integers(1, 4))
            value[s:s + L] += rng.choice([-1, 1]) * rng.uniform(55, 90)
        elif t == "outage":
            L = int(rng.integers(6, 18))
            value[s:s + L] = rng.uniform(0, 5, L)
        elif t == "level_shift":
            L = int(rng.integers(30, 70))
            value[s:s + L] += rng.choice([-1, 1]) * rng.uniform(35, 55)
        else:
            L = int(rng.integers(20, 40))
            value[s:s + L] += rng.normal(0, 22, L)
        label[s:s + L] = 1
        kind[s:s + L] = t
    return pd.DataFrame({"timestamp": idx, "value": value.round(3), "label": label, "type": kind})


def events(label: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of 1s as (start, end) inclusive index pairs."""
    padded = np.concatenate([[0], label, [0]])
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))

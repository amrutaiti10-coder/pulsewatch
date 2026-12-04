"""Anomaly detectors. Each exposes  fit(train_df)  and  score(df) -> np.ndarray  (higher = more anomalous).

Detectors are fitted on a *clean* training period; thresholds come from the training-score distribution,
so no test labels are ever used for tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .data import PER_DAY

EPS = 1e-9
MAD_SCALE = 1.4826


class StaticSigma:
    """Naive baseline: |x - mean| / std using global training statistics (ignores seasonality)."""
    name = "Static 3σ"

    def fit(self, train):
        self.mu, self.sd = train["value"].mean(), train["value"].std()
        return self

    def score(self, df):
        return (np.abs(df["value"] - self.mu) / (self.sd + EPS)).to_numpy()


class RollingRobustZ:
    """Robust z-score against the median/MAD of the *previous* day (the current point never pollutes its own baseline)."""
    name = "Rolling robust z"

    def __init__(self, window: int = PER_DAY):
        self.w = window

    def fit(self, train):
        return self

    def score(self, df):
        x = df["value"]
        med = x.rolling(self.w, min_periods=24).median().shift(1)
        mad = (x - med).abs().rolling(self.w, min_periods=24).median().shift(1)
        return ((x - med).abs() / (MAD_SCALE * mad + EPS)).fillna(0).to_numpy()


class EWMAControl:
    """EWMA forecast with winsorised updates, so a big anomaly can't drag the baseline toward itself."""
    name = "EWMA control chart"

    def __init__(self, alpha: float = 0.15, clip: float = 3.0):
        self.alpha, self.clip = alpha, clip

    def fit(self, train):
        return self

    def score(self, df):
        x = df["value"].to_numpy(dtype=float)
        level, var = x[0], np.var(np.diff(x[:PER_DAY])) / 2 + 1.0
        out = np.zeros(len(x))
        for i in range(1, len(x)):
            err = x[i] - level
            sd = np.sqrt(var)
            out[i] = abs(err) / sd
            err_c = np.clip(err, -self.clip * sd, self.clip * sd)
            level += self.alpha * err_c
            var = (1 - self.alpha) * var + self.alpha * err_c ** 2
        return out


class SeasonalResidual:
    """Learns the typical value for every (weekday/weekend, time-of-day) slot, then scores robust-z of the residual."""
    name = "Seasonal residual"

    def fit(self, train):
        t = train.assign(slot=np.arange(len(train)) % PER_DAY, we=(train["timestamp"].dt.dayofweek >= 5).astype(int))
        self.profile = t.groupby(["we", "slot"])["value"].median()
        self.profile = self.profile.reindex(pd.MultiIndex.from_product([[0, 1], range(PER_DAY)])).interpolate().bfill().ffill()
        resid = self.residual(train)
        self.sd = MAD_SCALE * np.median(np.abs(resid - np.median(resid))) + EPS
        return self

    def baseline(self, df) -> np.ndarray:
        slot = (df["timestamp"].dt.hour * 4 + df["timestamp"].dt.minute // 15).to_numpy()
        we = (df["timestamp"].dt.dayofweek >= 5).astype(int).to_numpy()
        return self.profile.loc[list(zip(we, slot))].to_numpy()

    def residual(self, df) -> np.ndarray:
        r = df["value"].to_numpy() - self.baseline(df)
        # Follow the slow trend using the median residual of the previous 12 hours (never including the current point).
        drift = pd.Series(r).rolling(48, min_periods=8).median().shift(1).fillna(0).to_numpy()
        return r - drift

    def score(self, df):
        return np.abs(self.residual(df)) / self.sd


class IsolationForestDetector:
    """Isolation Forest over residual-based window features (level, change, local volatility, local drift)."""
    name = "Isolation Forest"

    def __init__(self, seed: int = 0):
        self.seasonal, self.seed = SeasonalResidual(), seed

    def _features(self, df):
        r = pd.Series(self.seasonal.residual(df)) / self.seasonal.sd
        return np.column_stack([r, r.diff().fillna(0), r.rolling(8, min_periods=1).std().fillna(0),
                                r.rolling(8, min_periods=1).mean(), r.rolling(24, min_periods=1).mean()])

    def fit(self, train):
        self.seasonal.fit(train)
        self.model = IsolationForest(n_estimators=200, contamination="auto", random_state=self.seed).fit(self._features(train))
        return self

    def score(self, df):
        return -self.model.score_samples(self._features(df))


class Ensemble:
    """Averages detector scores after dividing each by its own 99.5th-percentile on clean training data."""
    name = "Ensemble"

    def __init__(self, members=None):
        self.members = members or [SeasonalResidual(), EWMAControl(), IsolationForestDetector(), RollingRobustZ()]

    def fit(self, train):
        self.scale = []
        for m in self.members:
            m.fit(train)
            self.scale.append(np.quantile(m.score(train), 0.995) + EPS)
        return self

    def score(self, df):
        return np.mean([m.score(df) / s for m, s in zip(self.members, self.scale)], axis=0)


ALL = [StaticSigma, RollingRobustZ, EWMAControl, SeasonalResidual, IsolationForestDetector, Ensemble]

"""Event-level benchmark of every detector on several seeded synthetic series.

    python -m pulsewatch.evaluate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from .data import PER_DAY, events, generate
from .detectors import ALL

TOL = 3          # a detection within TOL steps after an event ends still counts
MERGE_GAP = 4    # flagged points closer than this form one alert


def alerts(flags: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > MERGE_GAP:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    return groups


def score_series(df: pd.DataFrame, scores: np.ndarray, threshold: float, train_len: int) -> dict:
    test_label = df["label"].to_numpy()[train_len:]
    test_scores = scores[train_len:]
    flags = test_scores >= threshold
    ev = events(test_label)
    detected, delays = 0, []
    for s, e in ev:
        hit = np.flatnonzero(flags[s:e + 1 + TOL])
        if hit.size:
            detected += 1
            delays.append(int(hit[0]))
    covered = np.zeros(len(flags), dtype=bool)
    for s, e in ev:
        covered[max(0, s - TOL): e + 1 + TOL] = True
    false_alerts = [a for a in alerts(flags & ~covered)]
    days = len(test_label) / PER_DAY
    return {"events": len(ev), "detected": detected, "delays": delays, "false_alerts": len(false_alerts), "days": days,
            "f1": f1_score(test_label, flags, zero_division=0), "ap": average_precision_score(test_label, test_scores)}


def run(seeds=range(5), train_days: int = 30, days: int = 60, quantile: float = 0.999) -> pd.DataFrame:
    totals = {cls.name: {"events": 0, "detected": 0, "delays": [], "false_alerts": 0, "days": 0.0, "f1": [], "ap": []} for cls in ALL}
    for seed in seeds:
        df = generate(days=days, train_days=train_days, seed=seed)
        n_train = train_days * PER_DAY
        train = df.iloc[:n_train].reset_index(drop=True)
        for cls in ALL:
            det = cls().fit(train)
            thr = np.quantile(det.score(train), quantile)    # threshold from CLEAN TRAINING scores only
            r = score_series(df, det.score(df), thr, n_train)
            t = totals[cls.name]
            t["events"] += r["events"]; t["detected"] += r["detected"]; t["delays"] += r["delays"]
            t["false_alerts"] += r["false_alerts"]; t["days"] += r["days"]; t["f1"].append(r["f1"]); t["ap"].append(r["ap"])
    rows = []
    for name, t in totals.items():
        rows.append({"detector": name, "event_recall": t["detected"] / t["events"],
                     "false_alerts_per_day": t["false_alerts"] / t["days"],
                     "mean_delay_min": 15 * float(np.mean(t["delays"])) if t["delays"] else float("nan"),
                     "point_f1": float(np.mean(t["f1"])), "avg_precision": float(np.mean(t["ap"]))})
    return pd.DataFrame(rows).set_index("detector")


if __name__ == "__main__":
    table = run()
    print("5 synthetic series x 30 test days each, thresholds learned on clean training data only\n")
    print(table.round(3).to_string())

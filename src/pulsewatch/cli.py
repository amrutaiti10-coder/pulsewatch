"""    pulsewatch benchmark
       pulsewatch detect metrics.csv --train-days 14      (columns: timestamp,value at 15-minute resolution)"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data import PER_DAY
from .detectors import Ensemble
from .evaluate import alerts, run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pulsewatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("benchmark")
    d = sub.add_parser("detect")
    d.add_argument("csv")
    d.add_argument("--train-days", type=int, default=14)
    a = ap.parse_args(argv)
    if a.cmd == "benchmark":
        print(run().round(3).to_string())
        return
    df = pd.read_csv(a.csv, parse_dates=["timestamp"])
    n_train = a.train_days * PER_DAY
    det = Ensemble().fit(df.iloc[:n_train].reset_index(drop=True))
    scores = det.score(df)
    thr = np.quantile(scores[:n_train], 0.999)
    found = alerts(scores >= thr)
    found = [(s, e) for s, e in found if s >= n_train]
    print(f"{len(found)} alerts after the training period")
    for s, e in found:
        print(f"  {df['timestamp'][s]} → {df['timestamp'][e]}  peak score {scores[s:e + 1].max() / thr:.1f}x threshold")


if __name__ == "__main__":
    main()

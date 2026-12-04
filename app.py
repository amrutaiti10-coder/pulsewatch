"""Streamlit dashboard:  python -m streamlit run app.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pulsewatch.data import PER_DAY, ANOMALY_TYPES, generate
from pulsewatch.detectors import ALL
from pulsewatch.evaluate import alerts, run

st.set_page_config(page_title="PulseWatch", page_icon="📈", layout="wide")
st.title("📈 PulseWatch: anomaly detection for server metrics")
st.caption("Six detectors on a seasonal metric with injected spikes, outages, level shifts and variance bursts. "
           "Every detector is causal, so replaying the series is exactly what a live stream would see.")

with st.sidebar:
    seed = st.number_input("Series seed", 0, 50, 0)
    name = st.selectbox("Detector", [c.name for c in ALL], index=len(ALL) - 1)
    q = st.slider("Threshold quantile (on clean training scores)", 0.99, 0.9995, 0.999, 0.0005)

df = generate(seed=seed)
n_train = 30 * PER_DAY
det = next(c for c in ALL if c.name == name)().fit(df.iloc[:n_train].reset_index(drop=True))
scores = det.score(df)
thr = np.quantile(scores[:n_train], q)
flags = scores >= thr

end = st.slider("Replay: show data up to", n_train + PER_DAY, len(df), len(df), PER_DAY // 2,
                help="Drag to replay the stream as it would have looked in real time.")
view = slice(n_train - 2 * PER_DAY, end)
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(df["timestamp"][view], df["value"][view], lw=0.8, color="#4c78a8")
for s, e in __import__("pulsewatch.data", fromlist=["events"]).events(df["label"].to_numpy()[: end]):
    ax.axvspan(df["timestamp"][s], df["timestamp"][min(e, len(df) - 1)], color="orange", alpha=0.25)
hit = np.flatnonzero(flags[: end])
hit = hit[hit >= n_train]
ax.scatter(df["timestamp"][hit], df["value"][hit], color="red", s=14, zorder=3)
ax.axvline(df["timestamp"][n_train], ls="--", color="gray")
ax.set_title(f"{name}: red = flagged, orange = true anomalies, dashed line = end of training")
st.pyplot(fig)

n_alerts = len([a for a in alerts(flags[: end]) if a[0] >= n_train])
st.metric("Alerts raised so far", n_alerts)
st.subheader("Benchmark (5 series, thresholds from training data only)")
st.dataframe(run().round(3), width="stretch")

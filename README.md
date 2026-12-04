# PulseWatch 📈

[![CI](https://github.com/amrutaiti10-coder/pulsewatch/actions/workflows/ci.yml/badge.svg)](https://github.com/amrutaiti10-coder/pulsewatch/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**Anomaly detection for server metrics that understands seasonality.** A static threshold fires every afternoon
when traffic peaks and sleeps through anomalies at 3 a.m. PulseWatch learns the normal weekday/weekend daily shape,
scores deviations from it, and is evaluated the way on-call engineers actually care: *did it catch the incident, how fast,
and how many false pages did it send?*

![detections](assets/detections.png)

## Detectors (all implemented from scratch on pandas / scikit-learn)

| Detector | Idea |
|---|---|
| Static 3σ | Naive baseline: global mean ± 3 standard deviations |
| Rolling robust z | Median/MAD of the previous day, never including the current point |
| EWMA control chart | Exponential forecast with winsorised updates so anomalies can't drag the baseline |
| **Seasonal residual** | Median profile per (weekday/weekend × time-of-day) slot + trend drift, scoring the residual |
| Isolation Forest | Trained on residual features: level, change, local volatility, local drift |
| **Ensemble** | Mean of members, each scaled by its own clean-training 99.9th percentile |

Anomaly types injected: **spikes, outages (drop to ~0), level shifts and variance bursts**.

## Results

5 seeded series × 30 unseen days each (about 120 anomaly events). Thresholds come **only from clean training scores**
(99.9th percentile), and no test labels are used for tuning.

| Detector | Event recall | False alerts / day | Mean delay | Avg precision |
|---|---|---|---|---|
| Static 3σ | 72.5% | 0.39 | 82 min | 0.548 |
| Rolling robust z | 64.2% | 0.21 | 32 min | 0.501 |
| EWMA control chart | 82.5% | 0.04 | 56 min | 0.296 |
| **Seasonal residual** | **100%** | 0.35 | **6 min** | 0.609 |
| Isolation Forest | 100% | 0.92 | 9 min | 0.641 |
| **Ensemble** | **100%** | 0.41 | 11 min | **0.648** |

**Takeaways**
- Seasonality-aware detectors catch **every event** within minutes. The static baseline misses over a quarter of them and takes more than an hour on average.
- Isolation Forest is the most sensitive but also the noisiest (0.92 false alerts/day). The ensemble keeps its ranking quality with less than half the noise.
- EWMA raises almost no false alerts, but it adapts to level shifts and so misses them; it is better as a member of the ensemble than alone.
- **All detectors are causal** (they use only past data); a test proves a prefix scores identically to the full series, so the same code works on a live stream.

> The data is synthetic, so absolute numbers are indicative. Real metrics bring missing data, holidays and deploy-related
> shifts, which are good next steps. Reproduce with `python -m pulsewatch.evaluate`.

## Quick start
```bash
git clone https://github.com/amrutaiti10-coder/pulsewatch && cd pulsewatch
pip install -e ".[dev,ui]"
python -m pytest -q                       # 8 tests, including the causality test
python -m pulsewatch.evaluate             # reproduces the table above
python -m streamlit run app.py            # dashboard with a "replay the stream" slider
pulsewatch detect metrics.csv --train-days 14   # your own CSV: timestamp,value at 15-minute resolution
```

## Project structure
```
src/pulsewatch/  data.py · detectors.py · evaluate.py · cli.py
app.py           Streamlit replay dashboard
tests/           pytest suite
```

## Next steps
Multi-metric correlation, holiday calendars, alert deduplication and a Slack webhook.

## License
MIT

import numpy as np
import pytest

from pulsewatch.data import ANOMALY_TYPES, PER_DAY, events, generate
from pulsewatch.detectors import ALL, Ensemble, SeasonalResidual, StaticSigma
from pulsewatch.evaluate import alerts, run, score_series


@pytest.fixture(scope="module")
def df():
    return generate(seed=3)


def test_data_is_reproducible_and_training_period_is_clean(df):
    again = generate(seed=3)
    assert df.equals(again)
    assert df["label"].iloc[: 30 * PER_DAY].sum() == 0
    assert set(df["type"][df.label == 1]) == set(ANOMALY_TYPES)


def test_events_helper():
    assert events(np.array([0, 1, 1, 0, 0, 1, 0, 1])) == [(1, 2), (5, 5), (7, 7)]


def test_alert_grouping_merges_nearby_points():
    flags = np.zeros(30, dtype=bool)
    flags[[3, 4, 6, 20]] = True
    assert alerts(flags) == [(3, 6), (20, 20)]


def test_seasonal_baseline_tracks_normal_behaviour(df):
    train = df.iloc[: 30 * PER_DAY].reset_index(drop=True)
    model = SeasonalResidual().fit(train)
    s = model.score(df)
    assert np.median(s[:30 * PER_DAY]) < 1.5                      # normal data scores low
    assert s[df.label.to_numpy() == 1].mean() > 3 * s[df.label.to_numpy() == 0].mean()


def test_detectors_are_causal(df):
    """Scores for a prefix must equal scores computed with the future available, so the detectors can run on a live stream."""
    train = df.iloc[: 30 * PER_DAY].reset_index(drop=True)
    k = 1500 + 30 * PER_DAY
    for cls in ALL:
        det = cls().fit(train)
        full, prefix = det.score(df), det.score(df.iloc[:k].reset_index(drop=True))
        np.testing.assert_allclose(prefix, full[:k], rtol=1e-6, atol=1e-6, err_msg=cls.name)


def test_event_scoring_counts_detections_and_false_alerts():
    import pandas as pd
    label = np.zeros(400, dtype=int)
    label[300:310] = 1
    scores = np.zeros(400)
    scores[302] = 10          # inside the event -> detected, delay 2
    scores[150] = 10          # outside any event -> one false alert
    r = score_series(pd.DataFrame({"label": label}), scores, 5.0, train_len=100)
    assert r["detected"] == 1 and r["delays"] == [2] and r["false_alerts"] == 1


def test_seasonality_aware_detectors_beat_static_baseline():
    table = run(seeds=range(3))
    assert table.loc["Seasonal residual", "event_recall"] >= 0.95
    assert table.loc["Seasonal residual", "mean_delay_min"] < table.loc["Static 3σ", "mean_delay_min"]
    assert table.loc["Ensemble", "avg_precision"] > table.loc["Static 3σ", "avg_precision"]
    assert table.loc["Ensemble", "false_alerts_per_day"] < 1.0


def test_ensemble_fits_and_scores_right_shape(df):
    train = df.iloc[: 30 * PER_DAY].reset_index(drop=True)
    assert Ensemble().fit(train).score(df).shape == (len(df),)
    assert StaticSigma().fit(train).score(df).min() >= 0

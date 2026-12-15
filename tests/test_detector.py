import numpy as np
import pandas as pd
import pytest

from frp.detector import detect_anomalies, detect_events, evaluate_detection
from frp.synthetic import SyntheticConfig, generate_well_history


def _series_df(values: np.ndarray, downtime: np.ndarray | None = None) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame(
        {
            "well_id": "W1",
            "date": pd.date_range("2023-01-01", periods=n, freq="D"),
            "oil_production_m3": values.astype(float),
            "downtime_hours": (
                np.zeros(n) if downtime is None else downtime.astype(float)
            ),
        }
    )


def test_constant_series_no_alerts() -> None:
    df = _series_df(np.full(200, 100.0))
    out = detect_anomalies(df, min_history=30, min_residuals=10)
    assert not out.loc[out["eligible"], "is_alert"].any()


def test_step_drop_detected_and_level_not_contaminated() -> None:
    values = np.concatenate(
        [np.full(120, 100.0), np.full(20, 40.0), np.full(60, 100.0)]
    )
    # Small deterministic wiggle so the robust sigma is not degenerate.
    values = values + np.sin(np.arange(len(values)) / 3.0) * 2.0
    out = detect_anomalies(_series_df(values), min_history=30, min_residuals=10)

    during = out.iloc[120:140]
    assert during["is_alert"].mean() > 0.8
    # After recovery the detector must stop alerting (level was frozen,
    # not dragged down to 40 during the event).
    after = out.iloc[145:]
    assert not after["is_alert"].any()

    events = detect_events(out, max_gap_days=3)
    assert len(events) == 1
    assert events.iloc[0]["estimated_lost_m3"] > 800.0


def test_full_downtime_day_does_not_alert() -> None:
    values = np.full(150, 100.0) + np.sin(np.arange(150) / 3.0) * 2.0
    downtime = np.zeros(150)
    downtime[100] = 24.0
    values[100] = 0.0
    out = detect_anomalies(
        _series_df(values, downtime), min_history=30, min_residuals=10
    )
    assert not out.iloc[100]["is_alert"]
    assert out.iloc[100]["expected_oil"] == pytest.approx(0.0)


def test_partial_downtime_uses_uptime_normalised_level() -> None:
    # Half the day down at steady full-rate: oil halves, no anomaly.
    values = np.full(150, 100.0) + np.sin(np.arange(150) / 3.0) * 2.0
    downtime = np.zeros(150)
    downtime[80:] = 12.0
    values[80:] *= 0.5
    out = detect_anomalies(
        _series_df(values, downtime), min_history=30, min_residuals=10
    )
    assert not out.loc[out["eligible"], "is_alert"].any()


def test_events_grouping_with_gap() -> None:
    dates = pd.date_range("2023-01-01", periods=40, freq="D")
    daily = pd.DataFrame(
        {
            "well_id": "W1",
            "date": dates,
            "oil_production_m3": 50.0,
            "expected_oil": 100.0,
            "is_alert": False,
        }
    )
    daily.loc[[5, 6, 9], "is_alert"] = True  # gap of 2 non-alert days
    daily.loc[[20], "is_alert"] = True
    events = detect_events(daily, max_gap_days=3, min_alert_days=1)
    assert len(events) == 2
    first = events.iloc[0]
    assert first["n_alert_days"] == 3
    assert first["duration_days"] == 5
    # Lost over the whole span (including the gap days): 5 days x 50.
    assert first["estimated_lost_m3"] == pytest.approx(250.0)
    # Persistence filter drops the single-alert second event.
    persistent = detect_events(daily, max_gap_days=3, min_alert_days=3)
    assert len(persistent) == 1


def test_evaluate_detection_known_case() -> None:
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    daily = pd.DataFrame(
        {
            "well_id": "W1",
            "date": dates,
            "oil_production_m3": 100.0,
            "downtime_hours": 0.0,
            "expected_oil_m3": 100.0,
            "is_anomaly": False,
            "anomaly_type": "none",
            "anomaly_event_id": "none",
            "eligible": True,
        }
    )
    daily.loc[100:119, "oil_production_m3"] = 40.0
    daily.loc[100:119, "is_anomaly"] = True
    daily.loc[100:119, "anomaly_type"] = "abrupt_drop"
    daily.loc[100:119, "anomaly_event_id"] = "W1_A1"
    daily = detect_anomalies(daily.drop(columns=["eligible"]), min_history=30, min_residuals=10)
    events = detect_events(daily)
    metrics = evaluate_detection(daily, events)

    assert metrics["event_recall"] == pytest.approx(1.0)
    assert metrics["event_precision"] == pytest.approx(1.0)
    assert metrics["lost_ratio_median"] == pytest.approx(1.0, abs=0.25)


def test_integration_on_generated_data() -> None:
    df = generate_well_history(SyntheticConfig(n_wells=3, n_days=730, seed=7))
    out = detect_anomalies(df)
    assert out["is_alert"].sum() > 0
    assert not out.loc[~out["eligible"], "is_alert"].any()
    assert out.loc[out["is_alert"], "expected_oil"].gt(0).all()

    events = detect_events(out)
    assert (events["estimated_lost_m3"] >= 0).all()
    metrics = evaluate_detection(out, events)
    assert 0.0 <= metrics["event_precision"] <= 1.0
    assert 0.0 <= metrics["event_recall"] <= 1.0
    assert metrics["n_true_events"] > 0


def test_detector_ignores_label_columns() -> None:
    # Scrambling ground-truth labels must not change detector output.
    df = generate_well_history(SyntheticConfig(n_wells=2, n_days=365, seed=3))
    base = detect_anomalies(df)
    scrambled = df.copy()
    scrambled["is_anomaly"] = ~scrambled["is_anomaly"]
    scrambled["expected_oil_m3"] = 0.0
    other = detect_anomalies(scrambled)
    assert base["is_alert"].equals(other["is_alert"])
    assert np.allclose(base["expected_oil"], other["expected_oil"], equal_nan=True)


def test_validation_errors() -> None:
    df = _series_df(np.full(10, 100.0))
    with pytest.raises(ValueError, match="missing required columns"):
        detect_anomalies(df.drop(columns=["downtime_hours"]))
    with pytest.raises(ValueError):
        detect_anomalies(df, alpha=0.0)

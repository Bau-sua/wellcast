import numpy as np
import pandas as pd
import pytest

from frp.backtest import NaiveLastValue, run_backtest
from frp.intervals import (
    add_prediction_intervals,
    evaluate_intervals,
    intervals_for_forecast,
)
from frp.synthetic import SyntheticConfig, generate_well_history


def _manual_preds() -> pd.DataFrame:
    residuals = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 999.0]
    origins = pd.date_range("2023-01-01", periods=8, freq="10D")
    return pd.DataFrame(
        {
            "well_id": "W1",
            "origin_date": origins,
            "forecast_date": origins + pd.Timedelta(days=1),
            "horizon": 1,
            "model": "m",
            "y_true": [100.0 + r for r in residuals],
            "y_pred": 100.0,
        }
    )


def test_intervals_use_only_past_residuals() -> None:
    out = add_prediction_intervals(
        _manual_preds(), levels=(0.8,), min_calibration=4
    )
    # First calibrated origin is index 4 (four past residuals available).
    calibrated_origins = sorted(out["origin_date"].unique())
    assert calibrated_origins[0] == pd.Timestamp("2023-01-01") + pd.Timedelta(days=40)

    last = out.iloc[-1]  # origin index 7, past residuals are the first 7
    lo_q, hi_q = np.quantile([-30, -20, -10, 0, 10, 20, 30], [0.1, 0.9])
    assert last["interval_lower"] == pytest.approx(100.0 + lo_q)
    assert last["interval_upper"] == pytest.approx(100.0 + hi_q)
    # The target origin's own huge residual (999) must not enter calibration:
    # its upper bound stays below 100 + 30 + slack.
    assert last["interval_upper"] < 150.0


@pytest.fixture(scope="module")
def small_intervals() -> pd.DataFrame:
    df = generate_well_history(SyntheticConfig(n_wells=2, n_days=730, seed=7))
    preds = run_backtest(
        df, models=[NaiveLastValue()], horizon=30, min_history=365, step=30
    )
    return add_prediction_intervals(preds, levels=(0.8,), min_calibration=10)


def test_integration_shape_and_bounds(small_intervals: pd.DataFrame) -> None:
    out = small_intervals
    # 12 origins/well in the backtest; origins 10 and 11 are calibrated.
    assert out["origin_date"].nunique() == 2
    assert out.groupby(["well_id", "origin_date"]).size().eq(30).all()
    assert (out["interval_lower"] >= 0).all()
    assert (out["interval_lower"] <= out["interval_upper"]).all()
    assert np.isfinite(out[["interval_lower", "interval_upper"]]).all().all()


def test_no_leakage_perturbing_future_y_true(small_intervals: pd.DataFrame) -> None:
    df = generate_well_history(SyntheticConfig(n_wells=2, n_days=730, seed=7))
    preds = run_backtest(
        df, models=[NaiveLastValue()], horizon=30, min_history=365, step=30
    )
    cutoff = preds["forecast_date"].min() + pd.Timedelta(days=690)
    perturbed = preds.copy()
    perturbed.loc[perturbed["forecast_date"] >= cutoff, "y_true"] *= 5.0
    out2 = add_prediction_intervals(
        perturbed, levels=(0.8,), min_calibration=10
    )

    keys = ["well_id", "origin_date", "horizon", "interval_level"]
    before = small_intervals[small_intervals["origin_date"] < cutoff].sort_values(keys)
    after = out2[out2["origin_date"] < cutoff].sort_values(keys)
    assert len(before) == len(after) > 0
    np.testing.assert_allclose(
        before["interval_lower"].to_numpy(), after["interval_lower"].to_numpy()
    )
    np.testing.assert_allclose(
        before["interval_upper"].to_numpy(), after["interval_upper"].to_numpy()
    )


def test_evaluate_intervals_known_values() -> None:
    frame = pd.DataFrame(
        {
            "model": "m",
            "interval_level": 0.8,
            "y_true": [50.0, 70.0, 30.0, 55.0],
            "interval_lower": 40.0,
            "interval_upper": 60.0,
        }
    )
    summary = evaluate_intervals(frame)
    row = summary.iloc[0]
    assert row["segment"] == "all"
    assert row["n"] == 4
    assert row["coverage"] == pytest.approx(0.5)
    assert row["mean_width"] == pytest.approx(20.0)
    # Misses by 10 with alpha=0.2: winkler = 20 + (2/0.2)*10 = 120 each.
    assert row["mean_winkler"] == pytest.approx((20.0 + 120.0 + 120.0 + 20.0) / 4)
    assert row["mean_width_rel"] == pytest.approx(20.0 / 51.25)


def test_intervals_for_forecast_known_quantiles() -> None:
    future = pd.DataFrame(
        {
            "forecast_date": pd.date_range("2024-01-02", periods=2, freq="D"),
            "horizon": [1, 2],
            "y_pred": [100.0, 100.0],
        }
    )
    calibration = pd.DataFrame(
        {
            "horizon": [1, 1, 1, 2, 2, 2],
            "residual": [-10.0, 0.0, 10.0, -20.0, 0.0, 20.0],
        }
    )
    out = intervals_for_forecast(future, calibration, levels=(0.8,))
    row1, row2 = out.iloc[0], out.iloc[1]
    lo1, hi1 = np.quantile([-10.0, 0.0, 10.0], [0.1, 0.9])
    lo2, hi2 = np.quantile([-20.0, 0.0, 20.0], [0.1, 0.9])
    assert row1["lower_80"] == pytest.approx(100.0 + lo1)
    assert row1["upper_80"] == pytest.approx(100.0 + hi1)
    assert row2["lower_80"] == pytest.approx(100.0 + lo2)
    assert row2["upper_80"] == pytest.approx(100.0 + hi2)


def test_validation_errors() -> None:
    preds = _manual_preds()
    with pytest.raises(ValueError):
        add_prediction_intervals(preds, levels=(1.5,))
    with pytest.raises(ValueError):
        add_prediction_intervals(preds, min_calibration=0)
    with pytest.raises(ValueError, match="missing required columns"):
        add_prediction_intervals(preds.drop(columns=["y_true"]))
    with pytest.raises(ValueError, match="missing required columns"):
        evaluate_intervals(preds)

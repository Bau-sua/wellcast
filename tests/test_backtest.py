import numpy as np
import pandas as pd
import pytest

from frp.backtest import (
    ARIMAModel,
    ExponentialSmoothing,
    HoltDamped,
    MovingAverage,
    NaiveLastValue,
    default_models,
    iter_origins,
    run_backtest,
    summarize_by_horizon,
    summarize_by_model,
)
from frp.synthetic import SyntheticConfig, generate_well_history


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return generate_well_history(SyntheticConfig(n_wells=3, n_days=730, seed=7))


@pytest.fixture(scope="module")
def preds(df: pd.DataFrame) -> pd.DataFrame:
    return run_backtest(df, horizon=30, min_history=365, step=30)


def test_iter_origins_boundaries() -> None:
    origins = iter_origins(1460, min_history=365, step=30, horizon=30)
    assert origins[0] == 365
    assert origins[-1] == 1415  # 365 + 35*30; next origin would exceed 1460-30
    assert len(origins) == 36
    assert iter_origins(100, min_history=365) == []


def test_baseline_models_on_constant_series() -> None:
    hist = pd.Series(np.full(50, 10.0))
    assert np.allclose(NaiveLastValue().fit_predict(hist, 5), 10.0)
    assert np.allclose(MovingAverage(30).fit_predict(hist, 5), 10.0)
    assert np.allclose(ExponentialSmoothing(0.1).fit_predict(hist, 5), 10.0)
    # Window larger than history uses whatever is available.
    assert np.allclose(MovingAverage(500).fit_predict(hist, 3), 10.0)


def test_prediction_shape_and_horizons(preds: pd.DataFrame) -> None:
    assert not preds.empty
    assert set(preds["horizon"].unique()) == set(range(1, 31))
    model_names = set(preds["model"].unique())
    assert model_names == {
        "naive_last",
        "moving_average_30",
        "moving_average_90",
        "exp_smoothing_0.1",
        "holt_damped_a0.1_b0.05_p0.9",
    }
    per_forecast = preds.groupby(["well_id", "origin_date", "model"]).size()
    assert (per_forecast == 30).all()
    assert (preds["y_pred"] >= 0).all()
    assert (preds["y_true"] >= 0).all()


def test_no_leakage_future_perturbation_does_not_change_predictions(
    df: pd.DataFrame, preds: pd.DataFrame
) -> None:
    # Perturb everything from a cutoff date onward; predictions made from
    # origins before the cutoff must be bit-identical.
    cutoff = df["date"].min() + pd.Timedelta(days=500)
    perturbed = df.copy()
    mask = perturbed["date"] >= cutoff
    perturbed.loc[mask, "oil_production_m3"] *= 5.0

    preds2 = run_backtest(perturbed, horizon=30, min_history=365, step=30)
    before = preds[preds["origin_date"] < cutoff].sort_values(
        ["well_id", "origin_date", "forecast_date", "model"]
    )
    after = preds2[preds2["origin_date"] < cutoff].sort_values(
        ["well_id", "origin_date", "forecast_date", "model"]
    )
    assert len(before) == len(after) > 0
    np.testing.assert_allclose(before["y_pred"].to_numpy(), after["y_pred"].to_numpy())


def _tiny_preds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "well_id": ["W1", "W1", "W1", "W1"],
            "horizon": [1, 2, 1, 2],
            "model": ["m", "m", "m", "m"],
            "y_true": [100.0, 100.0, 0.0, 50.0],
            "y_pred": [90.0, 110.0, 10.0, 50.0],
            "is_anomaly": [False, True, False, False],
            "downtime_hours": [0.0, 0.0, 24.0, 0.0],
        }
    )


def test_metrics_known_values_and_double_score() -> None:
    summary = summarize_by_model(_tiny_preds())
    all_row = summary[summary["segment"] == "all"].iloc[0]
    # errors: 10, 10, 10, 0 -> MAE 7.5; WAPE = 30 / 250 = 0.12
    assert all_row["n"] == 4
    assert all_row["mae"] == pytest.approx(7.5)
    assert all_row["rmse"] == pytest.approx(np.sqrt(75.0))
    assert all_row["wape"] == pytest.approx(0.12)

    clean_row = summary[summary["segment"] == "clean"].iloc[0]
    # clean excludes row 2 (anomaly) and row 3 (full downtime): rows 1 and 4.
    assert clean_row["n"] == 2
    assert clean_row["mae"] == pytest.approx(5.0)
    assert clean_row["wape"] == pytest.approx(10.0 / 150.0)


def test_summarize_by_horizon(preds: pd.DataFrame) -> None:
    by_h = summarize_by_horizon(preds)
    assert set(by_h["horizon"].unique()) == set(range(1, 31))
    assert {"all", "clean"} <= set(by_h["segment"].unique())
    assert by_h["wape"].between(0, 5).all()


def test_holt_damped_on_constant_and_linear_series() -> None:
    const = pd.Series(np.full(80, 10.0))
    assert np.allclose(HoltDamped().fit_predict(const, 10), 10.0)

    declining = pd.Series(100.0 - 0.5 * np.arange(100))
    # Responsive parameters for this check: with alpha=0.1 the level lags a
    # perfectly linear decline, which is expected smoothing behaviour.
    pred = HoltDamped(alpha=0.5, beta=0.5, phi=0.9).fit_predict(declining, 30)
    assert pred[0] < declining.iloc[-1]  # trend continues downward
    assert pred[-1] < pred[0]
    increments = np.abs(np.diff(pred))
    # Damping: each step's decline is smaller than the previous one.
    assert np.all(np.diff(increments) < 0)


def test_holt_damped_validation() -> None:
    with pytest.raises(ValueError):
        HoltDamped(alpha=0.0)
    with pytest.raises(ValueError):
        HoltDamped(phi=1.5)


def test_arima_on_small_series() -> None:
    t = np.arange(120)
    hist = pd.Series(np.linspace(100.0, 60.0, 120) + 2.0 * np.sin(t / 7.0))
    pred = ARIMAModel(1, 1, 1).fit_predict(hist, horizon=5)
    assert pred.shape == (5,)
    assert np.isfinite(pred).all()


def test_default_models_include_holt_exclude_arima() -> None:
    names = [m.name for m in default_models()]
    assert any(n.startswith("holt_damped") for n in names)
    assert not any(n.startswith("arima") for n in names)


def test_missing_columns_raise(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        run_backtest(df.drop(columns=["oil_production_m3"]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from frp.visualization import detector_figure, forecast_figure, portfolio_figure


def _trace_names(fig: go.Figure) -> set[str]:
    return {t.name for t in fig.data if t.name}


def test_forecast_figure_traces() -> None:
    history = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "oil_production_m3": np.linspace(100.0, 90.0, 10),
        }
    )
    future = pd.DataFrame(
        {
            "forecast_date": pd.date_range("2024-01-11", periods=3, freq="D"),
            "horizon": [1, 2, 3],
            "y_pred": [89.0, 88.0, 87.0],
            "lower_80": [84.0, 83.0, 82.0],
            "upper_80": [94.0, 93.0, 92.0],
            "lower_95": [79.0, 78.0, 77.0],
            "upper_95": [99.0, 98.0, 97.0],
        }
    )
    fig = forecast_figure(history, future)  # English by default
    assert isinstance(fig, go.Figure)
    names = _trace_names(fig)
    assert {"History", "30-day forecast", "80% interval", "95% interval"} <= names

    fig_es = forecast_figure(history, future, lang="es")
    names_es = _trace_names(fig_es)
    assert {"Histórico", "Forecast 30 días", "Intervalo 80 %", "Intervalo 95 %"} <= names_es

    with pytest.raises(ValueError, match="unsupported lang"):
        forecast_figure(history, future, lang="fr")


def test_detector_figure_traces_and_spans() -> None:
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "oil_production_m3": 100.0,
            "expected_oil": 100.0,
            "is_alert": False,
        }
    )
    daily.loc[5:9, "oil_production_m3"] = 40.0
    daily.loc[5:9, "is_alert"] = True
    events = pd.DataFrame(
        {
            "well_id": ["W1"],
            "start_date": [dates[5]],
            "end_date": [dates[9]],
        }
    )
    fig = detector_figure(daily, events)
    names = _trace_names(fig)
    assert {"Actual production", "Detector expectation", "Alert days"} <= names
    assert len(fig.layout.shapes) == 1


def test_portfolio_figure_traces() -> None:
    portfolio = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "total_oil": [100.0, 110.0, 90.0, 95.0, 105.0],
            "rolling_7d": [100.0, 105.0, 100.0, 98.75, 100.0],
        }
    )
    fig = portfolio_figure(portfolio)
    assert {"Total daily production", "7-day moving average"} <= _trace_names(fig)

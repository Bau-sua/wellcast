"""Pure Plotly figure builders for the dashboard.

These functions take plain DataFrames and return ``plotly.graph_objects``
figures. They know nothing about Streamlit, which keeps them unit-testable
without running the app.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

__all__ = ["forecast_figure", "detector_figure", "portfolio_figure"]

_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "history": "History",
        "forecast": "30-day forecast",
        "interval_80": "80% interval",
        "interval_95": "95% interval",
        "date": "Date",
        "oil": "Oil (m³/day)",
        "forecast_title": "Historical production and 30-day forecast",
        "actual": "Actual production",
        "expected": "Detector expectation",
        "alerts": "Alert days",
        "detector_title": "Actual vs expected production (detector)",
        "portfolio_total": "Total daily production",
        "rolling_7d": "7-day moving average",
        "portfolio_title": "Total portfolio production",
    },
    "es": {
        "history": "Histórico",
        "forecast": "Forecast 30 días",
        "interval_80": "Intervalo 80 %",
        "interval_95": "Intervalo 95 %",
        "date": "Fecha",
        "oil": "Petróleo (m³/día)",
        "forecast_title": "Producción histórica y forecast a 30 días",
        "actual": "Producción real",
        "expected": "Esperado por el detector",
        "alerts": "Días en alerta",
        "detector_title": "Producción real vs. esperada (detector)",
        "portfolio_total": "Producción total diaria",
        "rolling_7d": "Media móvil 7 días",
        "portfolio_title": "Producción total del portfolio",
    },
}


def _labels(lang: str) -> dict[str, str]:
    if lang not in _LABELS:
        raise ValueError(f"unsupported lang {lang!r}; expected one of {sorted(_LABELS)}")
    return _LABELS[lang]

HISTORY_COLOR = "rgb(55, 126, 184)"
FORECAST_COLOR = "rgb(228, 26, 28)"
EXPECTED_COLOR = "rgb(77, 175, 74)"
ALERT_COLOR = "rgb(228, 26, 28)"


def _band(fig: go.Figure, x, upper, lower, name: str, fillcolor: str) -> None:
    fig.add_trace(
        go.Scatter(
            name=f"{name} upper",
            x=x,
            y=upper,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            name=name,
            x=x,
            y=lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=fillcolor,
            hoverinfo="skip",
        )
    )


def forecast_figure(
    history: pd.DataFrame,
    future: pd.DataFrame,
    title: str | None = None,
    lang: str = "en",
) -> go.Figure:
    """History + 30-day forecast with 80 %/95 % calibrated bands.

    ``history`` needs ``date`` and ``oil_production_m3``; ``future`` needs
    ``forecast_date``, ``y_pred`` and the ``lower_80``/``upper_80``/
    ``lower_95``/``upper_95`` columns produced by
    :func:`frp.intervals.intervals_for_forecast`.
    """
    labels = _labels(lang)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name=labels["history"],
            x=history["date"],
            y=history["oil_production_m3"],
            mode="lines",
            line=dict(color=HISTORY_COLOR, width=1.2),
        )
    )
    fx = future["forecast_date"]
    if "upper_95" in future.columns:
        _band(
            fig,
            fx,
            future["upper_95"],
            future["lower_95"],
            labels["interval_95"],
            "rgba(228,26,28,0.10)",
        )
    if "upper_80" in future.columns:
        _band(
            fig,
            fx,
            future["upper_80"],
            future["lower_80"],
            labels["interval_80"],
            "rgba(228,26,28,0.22)",
        )
    fig.add_trace(
        go.Scatter(
            name=labels["forecast"],
            x=fx,
            y=future["y_pred"],
            mode="lines",
            line=dict(color=FORECAST_COLOR, width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=title or labels["forecast_title"],
        xaxis_title=labels["date"],
        yaxis_title=labels["oil"],
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
    )
    return fig


def detector_figure(
    daily: pd.DataFrame,
    events: pd.DataFrame,
    title: str | None = None,
    lang: str = "en",
) -> go.Figure:
    """Actual vs detector-expected production with alerts and event spans.

    ``daily`` needs ``date``, ``oil_production_m3``, ``expected_oil`` and
    ``is_alert``; ``events`` (may be empty) needs ``start_date``/``end_date``.
    """
    labels = _labels(lang)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name=labels["actual"],
            x=daily["date"],
            y=daily["oil_production_m3"],
            mode="lines",
            line=dict(color=HISTORY_COLOR, width=1.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            name=labels["expected"],
            x=daily["date"],
            y=daily["expected_oil"],
            mode="lines",
            line=dict(color=EXPECTED_COLOR, width=1.2, dash="dot"),
        )
    )
    alerts = daily[daily["is_alert"]]
    if not alerts.empty:
        fig.add_trace(
            go.Scatter(
                name=labels["alerts"],
                x=alerts["date"],
                y=alerts["oil_production_m3"],
                mode="markers",
                marker=dict(color=ALERT_COLOR, size=6, symbol="circle"),
            )
        )
    shapes = []
    if events is not None and not events.empty:
        for ev in events.itertuples(index=False):
            shapes.append(
                dict(
                    type="rect",
                    xref="x",
                    yref="paper",
                    x0=ev.start_date,
                    x1=pd.Timestamp(ev.end_date) + pd.Timedelta(days=1),
                    y0=0,
                    y1=1,
                    fillcolor="rgba(228,26,28,0.12)",
                    line=dict(width=0),
                )
            )
    fig.update_layout(
        title=title or labels["detector_title"],
        xaxis_title=labels["date"],
        yaxis_title=labels["oil"],
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
        shapes=shapes,
    )
    return fig


def portfolio_figure(
    daily_total: pd.DataFrame, title: str | None = None, lang: str = "en"
) -> go.Figure:
    """Total portfolio production per day.

    ``daily_total`` needs ``date`` and ``total_oil``.
    """
    labels = _labels(lang)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name=labels["portfolio_total"],
            x=daily_total["date"],
            y=daily_total["total_oil"],
            mode="lines",
            line=dict(color=HISTORY_COLOR, width=1.0),
        )
    )
    if "rolling_7d" in daily_total.columns:
        fig.add_trace(
            go.Scatter(
                name=labels["rolling_7d"],
                x=daily_total["date"],
                y=daily_total["rolling_7d"],
                mode="lines",
                line=dict(color=FORECAST_COLOR, width=1.6),
            )
        )
    fig.update_layout(
        title=title or labels["portfolio_title"],
        xaxis_title=labels["date"],
        yaxis_title=labels["oil"],
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
    )
    return fig

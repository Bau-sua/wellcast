"""Rolling-origin backtest harness for 30-day well production forecasts.

Method: for each well, repeatedly pretend we stand at time ``T`` (with at
least ``min_history`` days of history), forecast the next ``horizon`` days
using ONLY data up to ``T``, and score against what really happened. The
origin then advances by ``step`` days (non-overlapping horizons by default)
and the process repeats. Many origins average out the luck of any single
cut date.

Leakage rules enforced by design:

- Models receive a plain ``pd.Series`` of past oil production only. The
  ground-truth columns (``expected_oil_m3``, ``is_anomaly``, future
  ``pressure``/``choke_size``/``downtime_hours``) never reach ``fit_predict``
  -- they are joined into the result afterwards, for scoring only.
- A model that peeks at the future would change its predictions when future
  values are perturbed; ``tests/test_backtest.py`` asserts that invariance.

Scoring reports two views ("double score"):

- ``all``: every evaluated day, including injected anomalies and full
  downtime days that no univariate model can foresee.
- ``clean``: days that are not labelled anomalies and have < 24 h downtime.
  Model ranking should primarily use this view; ``all`` is the operational
  reality check.

Headline aggregate metric is WAPE = sum(|error|) / sum(|actual|), which --
unlike MAPE -- does not explode on (near-)zero production days.
"""

from __future__ import annotations

import warnings
from typing import Protocol

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["well_id", "date", "oil_production_m3"]


class ForecastModel(Protocol):
    name: str

    def fit_predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        """Forecast ``horizon`` steps from a history-only series."""
        ...


class NaiveLastValue:
    """Forecast = last observed production, repeated."""

    def __init__(self, name: str = "naive_last") -> None:
        self.name = name

    def fit_predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        return np.full(horizon, float(history.iloc[-1]))


class MovingAverage:
    """Forecast = mean of the last ``window`` observed days, repeated."""

    def __init__(self, window: int = 30) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.name = f"moving_average_{window}"

    def fit_predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        tail = history.iloc[-self.window :]
        return np.full(horizon, float(tail.mean()))


class ExponentialSmoothing:
    """Simple exponential smoothing (level only, flat forecast)."""

    def __init__(self, alpha: float = 0.1) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.name = f"exp_smoothing_{alpha:g}"

    def fit_predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        level = float(history.iloc[0])
        for value in history.iloc[1:]:
            level = self.alpha * float(value) + (1.0 - self.alpha) * level
        return np.full(horizon, level)


class HoltDamped:
    """Holt's linear trend with damped trend (ETS A,A_d).

    Level and trend are updated recursively; the trend contribution to
    step ``h`` is ``(phi + phi^2 + ... + phi^h) * trend``. With ``phi < 1``
    the forecast flattens at longer horizons instead of extrapolating a
    straight decline forever -- the right qualitative behaviour for wells,
    whose decline decelerates (Arps). Parameters are fixed defaults (no
    per-origin optimisation), which keeps the backtest fast and avoids
    quietly tuning on the evaluation windows.
    """

    def __init__(self, alpha: float = 0.1, beta: float = 0.05, phi: float = 0.9) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 < beta <= 1.0:
            raise ValueError("beta must be in (0, 1]")
        if not 0.0 < phi <= 1.0:
            raise ValueError("phi must be in (0, 1]")
        self.alpha = alpha
        self.beta = beta
        self.phi = phi
        self.name = f"holt_damped_a{alpha:g}_b{beta:g}_p{phi:g}"

    def fit_predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        values = history.to_numpy(dtype=float)
        if len(values) == 0:
            raise ValueError("history must not be empty")
        level = float(values[0])
        # Initial trend: average daily change over the first up-to-30
        # observations (far less noisy than the first difference).
        k = min(len(values) - 1, 30)
        trend = float((values[k] - values[0]) / k) if k > 0 else 0.0
        for y in values[1:]:
            prev_level, prev_trend = level, trend
            level = self.alpha * float(y) + (1.0 - self.alpha) * (
                level + self.phi * trend
            )
            trend = self.beta * (level - prev_level) + (1.0 - self.beta) * (
                self.phi * prev_trend
            )
        steps = np.arange(1, horizon + 1, dtype=float)
        if self.phi < 1.0:
            weights = self.phi * (1.0 - self.phi**steps) / (1.0 - self.phi)
        else:
            weights = steps
        return level + weights * trend


class ARIMAModel:
    """statsmodels ARIMA(p, d, q) refit at every origin.

    ``trend="t"`` is required by statsmodels when ``d > 0`` (a constant is
    eliminated by differencing; a linear trend in levels equals a drift in
    the differenced series). Fitting is comparatively expensive, so this
    model is deliberately NOT part of ``default_models()`` -- pass it
    explicitly and subsample origins for big panels. The import is lazy so
    baseline-only runs do not depend on statsmodels at import time. If a
    fit fails outright (e.g. a history dominated by zero-downtime streaks),
    it falls back to repeating the last observed value rather than
    aborting the whole backtest.
    """

    def __init__(self, p: int = 1, d: int = 1, q: int = 1) -> None:
        if p < 0 or d < 0 or q < 0:
            raise ValueError("p, d and q must be >= 0")
        self.order = (p, d, q)
        self.name = f"arima{p}{d}{q}"

    def fit_predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        values = history.to_numpy(dtype=float)
        if len(values) == 0:
            raise ValueError("history must not be empty")
        try:
            from statsmodels.tsa.arima.model import ARIMA

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = ARIMA(values, order=self.order, trend="t").fit()
                pred = np.asarray(fitted.forecast(steps=horizon), dtype=float).ravel()
            return pred
        except Exception:
            return np.full(horizon, float(values[-1]))


def default_models() -> list[ForecastModel]:
    # ARIMAModel is intentionally excluded: refitting ARIMA at every one of
    # ~2,880 origins is minutes of compute. Add it explicitly (with a
    # larger step) when comparing trend models on equal footing.
    return [
        NaiveLastValue(),
        MovingAverage(window=30),
        MovingAverage(window=90),
        ExponentialSmoothing(alpha=0.1),
        HoltDamped(),
    ]


def iter_origins(
    n_days: int, min_history: int = 365, step: int = 30, horizon: int = 30
) -> list[int]:
    """Origin indices (train = series[:origin], test = next ``horizon``)."""
    if step <= 0 or horizon <= 0 or min_history <= 0:
        raise ValueError("min_history, step and horizon must be positive")
    return list(range(min_history, n_days - horizon + 1, step))


def run_backtest(
    df: pd.DataFrame,
    models: list[ForecastModel] | None = None,
    horizon: int = 30,
    min_history: int = 365,
    step: int = 30,
) -> pd.DataFrame:
    """Run rolling-origin backtest. Returns one row per forecast step."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    models = models or default_models()

    has_labels = "is_anomaly" in df.columns
    has_downtime = "downtime_hours" in df.columns
    has_reservoir = "reservoir_type" in df.columns

    records: list[pd.DataFrame] = []
    for well_id, well in df.groupby("well_id", sort=True):
        well = well.sort_values("date")
        series = pd.Series(
            well["oil_production_m3"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(well["date"]),
            name="oil_production_m3",
        )
        reservoir = well["reservoir_type"].iloc[0] if has_reservoir else None
        for origin in iter_origins(len(series), min_history, step, horizon):
            history = series.iloc[:origin]
            test_index = series.index[origin : origin + horizon]
            y_true = series.iloc[origin : origin + horizon].to_numpy()
            origin_date = series.index[origin - 1]

            frame = pd.DataFrame(
                {
                    "well_id": well_id,
                    "origin_date": origin_date,
                    "forecast_date": test_index,
                    "horizon": np.arange(1, horizon + 1),
                    "y_true": y_true,
                }
            )
            if has_reservoir:
                frame["reservoir_type"] = reservoir
            if has_labels:
                frame["is_anomaly"] = well["is_anomaly"].to_numpy()[origin : origin + horizon]
            if has_downtime:
                frame["downtime_hours"] = well["downtime_hours"].to_numpy()[
                    origin : origin + horizon
                ]

            for model in models:
                pred = np.asarray(model.fit_predict(history, horizon), dtype=float)
                if pred.shape != (horizon,):
                    raise ValueError(
                        f"model {model.name!r} returned shape {pred.shape}, "
                        f"expected ({horizon},)"
                    )
                block = frame.copy()
                block["model"] = model.name
                block["y_pred"] = np.clip(pred, 0.0, None)  # oil cannot be negative
                records.append(block)

    if not records:
        return pd.DataFrame(
            columns=[
                "well_id", "origin_date", "forecast_date", "horizon", "model",
                "y_true", "y_pred",
            ]
        )
    return pd.concat(records, ignore_index=True)


def _with_segments(preds: pd.DataFrame) -> pd.DataFrame:
    """Overlapping views: every row belongs to ``all``; clean rows also to ``clean``."""
    work = preds.copy()
    work["segment"] = "all"
    if "is_anomaly" in preds.columns and "downtime_hours" in preds.columns:
        clean_mask = (~preds["is_anomaly"]) & (preds["downtime_hours"] < 24)
    elif "is_anomaly" in preds.columns:
        clean_mask = ~preds["is_anomaly"]
    else:
        return work
    clean = work.loc[clean_mask].copy()
    clean["segment"] = "clean"
    return pd.concat([work, clean], ignore_index=True)


def _aggregate(preds: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if preds.empty:
        return pd.DataFrame()
    work = _with_segments(preds)
    work["abs_error"] = (work["y_true"] - work["y_pred"]).abs()
    work["sq_error"] = (work["y_true"] - work["y_pred"]) ** 2

    grouped = work.groupby([*keys, "segment"], dropna=False)
    out = grouped.agg(
        n=("y_true", "size"),
        mae=("abs_error", "mean"),
        rmse=("sq_error", lambda s: float(np.sqrt(s.mean()))),
        sum_abs_error=("abs_error", "sum"),
        sum_actual=("y_true", lambda s: float(s.abs().sum())),
    ).reset_index()
    out["wape"] = out["sum_abs_error"] / out["sum_actual"].replace(0, np.nan)
    return out.drop(columns=["sum_abs_error", "sum_actual"])


def summarize_by_model(preds: pd.DataFrame) -> pd.DataFrame:
    """MAE / RMSE / WAPE per model, for the ``all`` and ``clean`` segments."""
    return _aggregate(preds, ["model"])


def summarize_by_horizon(preds: pd.DataFrame) -> pd.DataFrame:
    """Same metrics broken down by forecast horizon (1..30)."""
    return _aggregate(preds, ["model", "horizon"])


def summarize_by_well(preds: pd.DataFrame) -> pd.DataFrame:
    """Same metrics per well and model (clean segment = forecasting skill)."""
    return _aggregate(preds, ["model", "well_id"])

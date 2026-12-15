"""Prequential prediction intervals from backtest residuals.

A forecast interval for origin ``T`` and horizon ``h`` is calibrated with
residuals (``y_true - y_pred``) from *earlier* backtest origins of the same
model and well, per horizon. Only residuals whose ``forecast_date`` is on
or before ``T`` may be used -- a residual is only "known" once its forecast
window has actually elapsed. This is the rolling analogue of conformal
calibration: no future information enters any interval.

Design choices, deliberately:

- Empirical quantiles per (model, well, horizon): residual scale differs
  across wells and grows with horizon, so pooling raw residuals would
  produce intervals that are too wide for small wells and too narrow for
  large ones.
- Calibration uses **all** past residuals, including anomaly and downtime
  days. Filtering them out would require ground-truth labels at forecast
  time (not available in production) and would understate real uncertainty.
  Consequence: coverage on the ``clean`` segment tends to sit above the
  nominal level, while coverage on ``all`` days is the honest operational
  number.
- Origins with fewer than ``min_calibration`` realised residuals for a
  horizon emit no interval. The first origins of a backtest simply cannot
  be calibrated honestly from backtest residuals alone.
- Lower bounds are clipped at 0 (production cannot be negative).

Evaluation reports, per model / level / segment: empirical coverage,
mean width (absolute and relative to mean production) and the mean
Winkler interval score, which penalises both excessive width and misses
and is the proper way to compare intervals at a fixed nominal level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "well_id",
    "origin_date",
    "forecast_date",
    "horizon",
    "model",
    "y_true",
    "y_pred",
]


def add_prediction_intervals(
    preds: pd.DataFrame,
    levels: tuple[float, ...] = (0.8, 0.95),
    min_calibration: int = 10,
) -> pd.DataFrame:
    """Attach calibrated intervals to backtest predictions.

    Returns long-format rows (one per prediction x level) containing only
    calibrated forecasts, with ``interval_level``, ``interval_lower`` and
    ``interval_upper`` columns added.
    """
    if min_calibration < 1:
        raise ValueError("min_calibration must be >= 1")
    for level in levels:
        if not 0.0 < level < 1.0:
            raise ValueError(f"interval level must be in (0, 1), got {level}")
    missing = [c for c in REQUIRED_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    out_columns = [*preds.columns, "interval_level", "interval_lower", "interval_upper"]
    if preds.empty:
        return pd.DataFrame(columns=out_columns)

    work = preds.copy()
    work["origin_date"] = pd.to_datetime(work["origin_date"])
    work["forecast_date"] = pd.to_datetime(work["forecast_date"])
    work["residual"] = work["y_true"] - work["y_pred"]

    blocks: list[pd.DataFrame] = []
    for _, group in work.groupby(["model", "well_id"], sort=True):
        origins = sorted(pd.to_datetime(group["origin_date"].unique()))
        horizons = sorted(group["horizon"].unique())
        origin_pos = {o: i for i, o in enumerate(origins)}
        horizon_pos = {h: i for i, h in enumerate(horizons)}

        residuals = np.full((len(origins), len(horizons)), np.nan)
        forecast_dates = np.full(
            (len(origins), len(horizons)),
            np.datetime64("NaT", "ns"),
            dtype="datetime64[ns]",
        )
        for row in group.itertuples(index=False):
            i, j = origin_pos[row.origin_date], horizon_pos[row.horizon]
            residuals[i, j] = row.residual
            forecast_dates[i, j] = row.forecast_date

        grouped_rows = {
            origin: block.sort_values("horizon")
            for origin, block in group.groupby("origin_date", sort=True)
        }

        for j, origin in enumerate(origins):
            if j == 0:
                continue
            realised = forecast_dates[:j] <= np.datetime64(origin)
            quantiles: dict[tuple[int, float], tuple[float, float]] = {}
            for h_idx in range(len(horizons)):
                past = residuals[:j, h_idx][realised[:, h_idx]]
                past = past[~np.isnan(past)]
                if len(past) < min_calibration:
                    continue
                for level in levels:
                    alpha = 1.0 - level
                    lo, hi = np.quantile(past, [alpha / 2.0, 1.0 - alpha / 2.0])
                    quantiles[(h_idx, level)] = (float(lo), float(hi))
            if not quantiles:
                continue

            block = grouped_rows[origin]
            row_h_idx = block["horizon"].map(horizon_pos).to_numpy()
            for level in levels:
                keep = np.array(
                    [(h_idx, level) in quantiles for h_idx in row_h_idx], dtype=bool
                )
                if not keep.any():
                    continue
                emit = block.loc[keep].copy()
                idx = row_h_idx[keep]
                emit["interval_level"] = level
                emit["interval_lower"] = np.clip(
                    emit["y_pred"].to_numpy()
                    + np.array([quantiles[(i, level)][0] for i in idx]),
                    0.0,
                    None,
                )
                emit["interval_upper"] = emit["y_pred"].to_numpy() + np.array(
                    [quantiles[(i, level)][1] for i in idx]
                )
                blocks.append(emit)

    if not blocks:
        return pd.DataFrame(columns=out_columns)
    result = pd.concat(blocks, ignore_index=True)
    return result.drop(columns=["residual"]).sort_values(
        ["model", "well_id", "interval_level", "origin_date", "horizon"]
    ).reset_index(drop=True)


def _with_segments(preds: pd.DataFrame) -> pd.DataFrame:
    """Overlapping ``all`` / ``clean`` views, same convention as the backtest."""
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


def evaluate_intervals(interval_preds: pd.DataFrame) -> pd.DataFrame:
    """Coverage, width and Winkler score per model / level / segment."""
    required = ["model", "interval_level", "y_true", "interval_lower", "interval_upper"]
    missing = [c for c in required if c not in interval_preds.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if interval_preds.empty:
        return pd.DataFrame(
            columns=[
                "model", "interval_level", "segment", "n", "coverage",
                "mean_width", "mean_width_rel", "mean_winkler",
            ]
        )

    work = _with_segments(interval_preds)
    lower = work["interval_lower"].to_numpy(dtype=float)
    upper = work["interval_upper"].to_numpy(dtype=float)
    y = work["y_true"].to_numpy(dtype=float)
    alpha = 1.0 - work["interval_level"].to_numpy(dtype=float)

    work["covered"] = ((y >= lower) & (y <= upper)).astype(float)
    work["width"] = upper - lower
    winkler = work["width"].to_numpy(copy=True)
    below = y < lower
    above = y > upper
    winkler[below] += (2.0 / alpha[below]) * (lower[below] - y[below])
    winkler[above] += (2.0 / alpha[above]) * (y[above] - upper[above])
    work["winkler"] = winkler

    out = (
        work.groupby(["model", "interval_level", "segment"])
        .agg(
            n=("y_true", "size"),
            coverage=("covered", "mean"),
            mean_width=("width", "mean"),
            mean_winkler=("winkler", "mean"),
            mean_y=("y_true", "mean"),
        )
        .reset_index()
    )
    out["mean_width_rel"] = out["mean_width"] / out["mean_y"].replace(0, np.nan)
    return out.drop(columns=["mean_y"]).sort_values(
        ["model", "interval_level", "segment"]
    ).reset_index(drop=True)

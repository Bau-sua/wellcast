"""Residual-based anomaly detection for well production.

Detector design (per well, walking forward in time):

- A robust one-step-ahead expectation is maintained with simple
  exponential smoothing (``alpha=0.1``, the best-scoring baseline) over
  *uptime-normalised* production (``oil / uptime``), so known partial
  downtime does not masquerade as underperformance.
- Each day is scored against the expectation *before* that day is allowed
  to update the level: ``z = (expected - actual) / sigma`` where ``sigma``
  is a robust scale (1.4826 * MAD) of past non-alert normalised residuals.
- A day alerts when ``z >= z_threshold`` **and** the relative shortfall
  ``(expected - actual) / expected >= min_relative_shortfall``. Both
  conditions are required: statistical surprise alone flags trivial
  deviations on tiny wells, and a pure percentage threshold ignores the
  well's own volatility.
- **Alerted days do not update the level or the scale.** This is the key
  robustness property: a depressed level must not learn the anomaly it is
  supposed to catch. It also keeps the expected level clean for lost
  production estimation during the whole event.
- No alert is issued during warm-up (``min_history`` valid observations),
  on mostly-down days (``uptime < min_uptime``), or without a positive
  expectation. Ground-truth label columns are never read by the detector;
  they are used only by :func:`evaluate_detection`.

Daily alerts are then grouped into events allowing small gaps
(:func:`detect_events`), and event-level precision/recall plus lost
production estimation are validated against the injected ground truth
(:func:`evaluate_detection`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["well_id", "date", "oil_production_m3", "downtime_hours"]


def _robust_sigma(residuals: list[float], level: float) -> float:
    arr = np.asarray(residuals, dtype=float)
    med = np.median(arr)
    sigma = 1.4826 * np.median(np.abs(arr - med))
    # Floor: avoid a zero/tiny scale on suspiciously smooth stretches.
    return float(max(sigma, 0.03 * level, 1e-9))


def detect_anomalies(
    df: pd.DataFrame,
    alpha: float = 0.1,
    z_threshold: float = 2.5,
    min_relative_shortfall: float = 0.20,
    min_history: int = 60,
    min_uptime: float = 0.5,
    min_residuals: int = 30,
) -> pd.DataFrame:
    """Score every well-day with a robust one-step expectation.

    Adds ``expected_oil`` (detector expectation for that day, downtime
    included), ``alert_z`` (positive = below expectation; NaN when not
    scoreable), ``eligible`` and ``is_alert``.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if z_threshold <= 0 or min_relative_shortfall <= 0:
        raise ValueError("thresholds must be positive")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["well_id", "date"]).reset_index(drop=True)
    out["expected_oil"] = np.nan
    out["alert_z"] = np.nan
    out["eligible"] = False
    out["is_alert"] = False
    expected_pos = out.columns.get_loc("expected_oil")
    alert_z_pos = out.columns.get_loc("alert_z")
    eligible_pos = out.columns.get_loc("eligible")
    is_alert_pos = out.columns.get_loc("is_alert")

    for _, idx in out.groupby("well_id", sort=True).groups.items():
        idx = np.asarray(idx)
        oil = out.loc[idx, "oil_production_m3"].to_numpy(dtype=float)
        downtime = out.loc[idx, "downtime_hours"].to_numpy(dtype=float)
        uptime = np.clip(1.0 - downtime / 24.0, 0.0, 1.0)

        level: float | None = None
        residuals: list[float] = []
        valid_seen = 0

        for pos, row_idx in enumerate(idx):
            up = uptime[pos]
            if level is None:
                if up >= min_uptime:
                    level = oil[pos] / up
                    valid_seen += 1
                continue

            expected = level * up
            out.iat[row_idx, expected_pos] = expected

            if up < min_uptime or expected <= 0:
                continue
            normalised = oil[pos] / up
            shortfall = (level - normalised) / level

            eligible = valid_seen >= min_history and len(residuals) >= min_residuals
            out.iat[row_idx, eligible_pos] = eligible

            alert = False
            if eligible:
                sigma = _robust_sigma(residuals, level)
                z = (level - normalised) / sigma
                out.iat[row_idx, alert_z_pos] = z
                alert = z >= z_threshold and shortfall >= min_relative_shortfall
                out.iat[row_idx, is_alert_pos] = bool(alert)

            if not alert:
                prev_level = level
                level = alpha * normalised + (1.0 - alpha) * level
                residuals.append(float(normalised - prev_level))
                valid_seen += 1

    return out


def detect_events(
    daily: pd.DataFrame, max_gap_days: int = 3, min_alert_days: int = 3
) -> pd.DataFrame:
    """Group alert days into events, allowing gaps up to ``max_gap_days``.

    Events with fewer than ``min_alert_days`` alert days are discarded:
    isolated one-day alerts are overwhelmingly noise, while genuine
    operational events persist. On the synthetic validation set this
    persistence rule trades a small amount of event recall for a large
    gain in event precision (see aprendizaje/04).
    """
    required = ["well_id", "date", "is_alert", "expected_oil", "oil_production_m3"]
    missing = [c for c in required if c not in daily.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if max_gap_days < 0:
        raise ValueError("max_gap_days must be >= 0")
    if min_alert_days < 1:
        raise ValueError("min_alert_days must be >= 1")

    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    alerts = frame[frame["is_alert"]].sort_values(["well_id", "date"])
    if alerts.empty:
        return pd.DataFrame(
            columns=[
                "well_id", "event_id", "start_date", "end_date",
                "n_alert_days", "duration_days", "estimated_lost_m3",
            ]
        )

    events: list[dict] = []
    for well_id, group in alerts.groupby("well_id", sort=True):
        group = group.sort_values("date")
        gap = group["date"].diff() > pd.Timedelta(days=max_gap_days)
        event_no = gap.cumsum().fillna(1).astype(int)
        well_daily = frame[frame["well_id"] == well_id]
        for no, ev in group.groupby(event_no, sort=True):
            start, end = ev["date"].iloc[0], ev["date"].iloc[-1]
            span = well_daily[(well_daily["date"] >= start) & (well_daily["date"] <= end)]
            lost = float(np.clip(span["expected_oil"] - span["oil_production_m3"], 0, None).sum())
            events.append(
                {
                    "well_id": well_id,
                    "event_id": f"{well_id}_D{no}",
                    "start_date": start,
                    "end_date": end,
                    "n_alert_days": int(len(ev)),
                    "duration_days": int((end - start).days) + 1,
                    "estimated_lost_m3": lost,
                }
            )
    result = pd.DataFrame(events).sort_values(["well_id", "start_date"]).reset_index(drop=True)
    return result[result["n_alert_days"] >= min_alert_days].reset_index(drop=True)


def _true_events(daily: pd.DataFrame) -> pd.DataFrame:
    required = ["is_anomaly", "anomaly_event_id", "anomaly_type", "expected_oil_m3"]
    missing = [c for c in required if c not in daily.columns]
    if missing:
        raise ValueError(
            f"ground-truth columns required for evaluation, missing: {missing}"
        )
    truth = daily[daily["is_anomaly"] & (daily["anomaly_event_id"] != "none")]
    rows = []
    for (well_id, event_id), group in truth.groupby(["well_id", "anomaly_event_id"]):
        rows.append(
            {
                "well_id": well_id,
                "true_event_id": event_id,
                "anomaly_type": group["anomaly_type"].iloc[0],
                "start_date": group["date"].min(),
                "end_date": group["date"].max(),
                "true_lost_m3": float(
                    (group["expected_oil_m3"] - group["oil_production_m3"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _overlaps(a_start, a_end, b_start, b_end) -> bool:
    return a_start <= b_end and b_start <= a_end


def evaluate_detection(daily: pd.DataFrame, events: pd.DataFrame) -> dict:
    """Day/event precision-recall and lost-production error vs ground truth."""
    truth_events = _true_events(daily)

    eligible = daily[daily["eligible"]] if "eligible" in daily.columns else daily
    y = eligible["is_anomaly"].to_numpy(dtype=bool)
    pred = eligible["is_alert"].to_numpy(dtype=bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())

    def ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else 0.0

    day_precision = ratio(tp, tp + fp)
    day_recall = ratio(tp, tp + fn)
    day_f1 = ratio(2 * day_precision * day_recall, day_precision + day_recall)

    # Event matching by interval overlap within the same well.
    matched_detected = 0
    for ev in events.itertuples(index=False) if not events.empty else []:
        same = truth_events[truth_events["well_id"] == ev.well_id]
        if any(
            _overlaps(ev.start_date, ev.end_date, t.start_date, t.end_date)
            for t in same.itertuples(index=False)
        ):
            matched_detected += 1

    matched_true = 0
    lost_errors: list[float] = []
    lost_true: list[float] = []
    lost_est: list[float] = []
    for t in truth_events.itertuples(index=False) if not truth_events.empty else []:
        same = events[events["well_id"] == t.well_id] if not events.empty else events
        overlapping = [
            ev
            for ev in same.itertuples(index=False)
            if _overlaps(ev.start_date, ev.end_date, t.start_date, t.end_date)
        ]
        if overlapping:
            matched_true += 1
            est = float(sum(ev.estimated_lost_m3 for ev in overlapping))
            lost_est.append(est)
            lost_true.append(float(t.true_lost_m3))
            lost_errors.append(est - float(t.true_lost_m3))

    event_precision = ratio(matched_detected, len(events))
    event_recall = ratio(matched_true, len(truth_events))

    errors = np.asarray(lost_errors, dtype=float)
    lost_mae = float(np.mean(np.abs(errors))) if len(errors) else float("nan")
    lost_rmse = float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")
    lost_bias = float(np.mean(errors)) if len(errors) else float("nan")
    positive_true = np.asarray(lost_true)[np.asarray(lost_true) > 0] if lost_true else np.array([])
    positive_est = np.asarray(lost_est)[np.asarray(lost_true) > 0] if lost_true else np.array([])
    lost_ratio_median = (
        float(np.median(positive_est / positive_true)) if len(positive_true) else float("nan")
    )

    return {
        "day_precision": day_precision,
        "day_recall": day_recall,
        "day_f1": day_f1,
        "day_tp": tp,
        "day_fp": fp,
        "day_fn": fn,
        "event_precision": event_precision,
        "event_recall": event_recall,
        "n_detected_events": int(len(events)),
        "n_true_events": int(len(truth_events)),
        "lost_mae_m3": lost_mae,
        "lost_rmse_m3": lost_rmse,
        "lost_bias_m3": lost_bias,
        "lost_ratio_median": lost_ratio_median,
    }

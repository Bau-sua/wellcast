"""Physically plausible synthetic well-production data.

The generator is deliberately NOT ``normal distribution times a number``.
Each well follows an Arps decline curve whose parameters depend on the
reservoir type, and everyday operations are modelled on top of it:

- natural decline (Arps, hyperbolic with ``b <= 1`` so the long-term
  behaviour stays sane),
- choke settings that step up/down occasionally and scale the rate,
- downtime (partial or full days out of service),
- interventions (workovers) that reset the segment rate with a boost,
- water cut that grows with age, and a gas/oil ratio (GOR) per well,
- pressure that depletes with age and drops under drawdown/anomalies,
- multiplicative autocorrelated (AR(1)) daily noise.

Anomalies are injected on purpose and labelled (``is_anomaly``,
``anomaly_type``, ``anomaly_event_id``) so the detector built later can be
validated against ground truth.  ``expected_oil_m3`` is the clean rate
*without* the anomaly and *without* noise, but *with* choke, uptime and
intervention effects applied -- i.e. "what this well should have produced
that day given its planned operation".

These columns are ground truth for evaluation only.  Forecasting and
anomaly-detection code must never use them as features.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CHOKE_SIZES = np.array([12, 16, 24, 32, 40, 48, 56, 64], dtype=float)
ANOMALY_TYPES = ("abrupt_drop", "gradual_decline", "intermittent")


@dataclass(frozen=True)
class ReservoirParams:
    qi: tuple[float, float]  # initial rate, m3/d (at age 0)
    di: tuple[float, float]  # Arps initial decline rate, 1/day
    b: tuple[float, float]  # Arps curvature (<= 1)
    age0: tuple[int, int]  # age (days) already reached at window start
    water_cut0: tuple[float, float]
    water_cut_growth: tuple[float, float]  # per year
    gor: tuple[float, float]  # gas/oil ratio, m3/m3
    pressure0: tuple[float, float]  # bar, at age 0
    pressure_decline: tuple[float, float]  # bar/year


RESERVOIRS: dict[str, ReservoirParams] = {
    "conventional": ReservoirParams(
        qi=(60.0, 300.0),
        di=(0.0005, 0.0020),
        b=(0.3, 0.8),
        age0=(30, 800),
        water_cut0=(0.10, 0.45),
        water_cut_growth=(0.02, 0.06),
        gor=(60.0, 180.0),
        pressure0=(180.0, 280.0),
        pressure_decline=(3.0, 10.0),
    ),
    "tight": ReservoirParams(
        qi=(120.0, 500.0),
        di=(0.004, 0.012),
        b=(0.7, 1.0),
        age0=(0, 300),
        water_cut0=(0.05, 0.25),
        water_cut_growth=(0.01, 0.04),
        gor=(150.0, 350.0),
        pressure0=(300.0, 450.0),
        pressure_decline=(10.0, 25.0),
    ),
    "heavy_oil": ReservoirParams(
        qi=(30.0, 120.0),
        di=(0.0002, 0.0006),
        b=(0.1, 0.4),
        age0=(30, 600),
        water_cut0=(0.50, 0.85),
        water_cut_growth=(0.005, 0.02),
        gor=(30.0, 80.0),
        pressure0=(120.0, 200.0),
        pressure_decline=(1.0, 4.0),
    ),
}


@dataclass(frozen=True)
class SyntheticConfig:
    n_wells: int = 80
    n_days: int = 365 * 4
    start_date: str = "2022-01-01"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_wells <= 0:
            raise ValueError("n_wells must be positive")
        if self.n_days <= 30:
            raise ValueError("n_days must be > 30")


def _arps(t_days: np.ndarray, qi: float, di: float, b: float) -> np.ndarray:
    """Arps decline: qi / (1 + b*Di*t)^(1/b); exponential when b ~ 0."""
    if b < 1e-6:
        return qi * np.exp(-di * t_days)
    return qi / (1.0 + b * di * t_days) ** (1.0 / b)


def _segment_rates(
    total_days: int,
    age0: int,
    qi: float,
    di: float,
    b: float,
    intervention_days: np.ndarray,
    boosts: np.ndarray,
) -> np.ndarray:
    """Piecewise Arps rates. Each intervention restarts the segment at
    age 0 from the previous day's rate times its boost factor."""
    rates = np.empty(total_days, dtype=float)
    boundaries = [0, *intervention_days.tolist(), total_days]
    for seg, start in enumerate(boundaries[:-1]):
        end = boundaries[seg + 1]
        if seg == 0:
            seg_qi = float(_arps(np.array([float(age0)]), qi, di, b)[0])
            offset = float(age0)
        else:
            idx = seg - 1  # which intervention opens this segment
            seg_qi = rates[start - 1] * float(boosts[idx])
            offset = 0.0
        t = np.arange(start, end) - start + offset
        rates[start:end] = _arps(t.astype(float), seg_qi, di, b)
    return rates


def _pick_times(
    rng: np.random.Generator,
    n_days: int,
    count: int,
    earliest: int,
    latest: int,
    min_gap: int,
) -> np.ndarray:
    """Random event start days inside [earliest, latest], mutually spaced."""
    if count <= 0 or latest <= earliest:
        return np.empty(0, dtype=int)
    chosen: list[int] = []
    attempts = 0
    while len(chosen) < count and attempts < count * 50 + 50:
        attempts += 1
        cand = int(rng.integers(earliest, latest + 1))
        if all(abs(cand - c) >= min_gap for c in chosen):
            chosen.append(cand)
    return np.array(sorted(chosen), dtype=int)


def _downtime_schedule(rng: np.random.Generator, n_days: int) -> np.ndarray:
    """Downtime hours per day: occasional events, partial edge days."""
    hours = np.zeros(n_days, dtype=float)
    day = 0
    while day < n_days:
        if rng.random() < 0.006:  # ~2 events/year/well
            duration = int(rng.integers(1, 7))  # 1-6 days
            for k in range(duration):
                if day + k >= n_days:
                    break
                if duration == 1:
                    hours[day + k] = float(rng.uniform(8.0, 24.0))
                elif k == 0 or k == duration - 1:
                    hours[day + k] = float(rng.uniform(4.0, 20.0))
                else:
                    hours[day + k] = 24.0
            day += duration + int(rng.integers(20, 90))
        else:
            day += 1
    return hours


def _choke_schedule(rng: np.random.Generator, n_days: int) -> np.ndarray:
    """Choke size (64ths of an inch); steps to a neighbour occasionally."""
    idx = int(rng.integers(0, len(CHOKE_SIZES)))
    sizes = np.empty(n_days, dtype=float)
    for t in range(n_days):
        sizes[t] = CHOKE_SIZES[idx]
        if rng.random() < 0.004:  # ~1.5 changes/year
            idx = int(np.clip(idx + rng.choice([-1, 1]), 0, len(CHOKE_SIZES) - 1))
    return sizes


def _anomaly_schedule(
    rng: np.random.Generator, well_id: str, n_days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (factor, type, event_id) arrays with injected anomalies."""
    factor = np.ones(n_days, dtype=float)
    types = np.full(n_days, "none", dtype=object)
    event_ids = np.full(n_days, "none", dtype=object)

    n_events = int(min(rng.poisson(1.5), 5))
    starts = _pick_times(rng, n_days, n_events, 60, max(60, n_days - 120), min_gap=120)
    for n, start in enumerate(starts):
        kind = str(rng.choice(ANOMALY_TYPES))
        event_id = f"{well_id}_A{n + 1}"
        if kind == "abrupt_drop":
            duration = int(rng.integers(7, 31))
            mag = float(rng.uniform(0.35, 0.65))
            seg = slice(start, min(start + duration, n_days))
            factor[seg] *= mag
        elif kind == "gradual_decline":
            duration = int(rng.integers(30, 91))
            end_mag = float(rng.uniform(0.45, 0.65))
            ramp = np.linspace(1.0, end_mag, duration)
            seg = slice(start, min(start + duration, n_days))
            factor[seg] *= ramp[: seg.stop - seg.start]
        else:  # intermittent
            duration = int(rng.integers(14, 46))
            seg = slice(start, min(start + duration, n_days))
            bad = rng.random(seg.stop - seg.start) < 0.5
            mag = float(rng.uniform(0.3, 0.6))
            vals = np.where(bad, mag, float(rng.uniform(0.85, 1.0)))
            factor[seg] *= vals
        types[seg] = kind
        event_ids[seg] = event_id
    return factor, types, event_ids


def _generate_well(
    rng: np.random.Generator,
    well_id: str,
    reservoir_type: str,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    p = RESERVOIRS[reservoir_type]
    n_days = len(dates)
    draw = lambda bounds: float(rng.uniform(bounds[0], bounds[1]))  # noqa: E731
    qi, di, b = draw(p.qi), draw(p.di), draw(p.b)
    age0 = int(rng.integers(p.age0[0], p.age0[1] + 1))
    wc0, wc_growth = draw(p.water_cut0), draw(p.water_cut_growth)
    gor0 = draw(p.gor)
    gor_trend = float(rng.uniform(0.0, 0.05))  # per year
    pressure0, pressure_decline = draw(p.pressure0), draw(p.pressure_decline)
    sigma = float(rng.uniform(0.06, 0.12))
    rho = 0.5

    # Interventions: 0-4 per well, spaced, never in the first/last 90 days.
    n_interv = int(min(rng.poisson(1.2), 4))
    intervention_days = _pick_times(
        rng, n_days, n_interv, 90, max(90, n_days - 90), min_gap=180
    )
    boosts = rng.uniform(1.05, 1.35, size=len(intervention_days))

    decline = _segment_rates(n_days, age0, qi, di, b, intervention_days, boosts)
    choke = _choke_schedule(rng, n_days)
    choke_factor = (choke / 32.0) ** 0.25
    downtime = _downtime_schedule(rng, n_days)
    uptime = 1.0 - downtime / 24.0

    anomaly_factor, anomaly_type, anomaly_event = _anomaly_schedule(rng, well_id, n_days)

    # AR(1) multiplicative noise.
    eps = np.empty(n_days, dtype=float)
    shock = rng.normal(0.0, sigma * np.sqrt(1.0 - rho**2), size=n_days)
    prev = rng.normal(0.0, sigma)
    for t in range(n_days):
        prev = rho * prev + shock[t]
        eps[t] = prev

    expected = decline * choke_factor * uptime
    oil = expected * anomaly_factor * np.exp(eps)

    age_days = age0 + np.arange(n_days)
    age_years = age_days / 365.0
    water_cut = np.minimum(wc0 + wc_growth * age_years, 0.95)
    water = np.where(oil > 0, oil * water_cut / np.maximum(1.0 - water_cut, 1e-9), 0.0)
    gor = gor0 * (1.0 + gor_trend * age_years)
    gas = oil * gor

    pressure = (
        pressure0
        - pressure_decline * age_years
        - 10.0 * (choke / 64.0)
    ) * (0.85 + 0.15 * anomaly_factor)
    pressure *= np.exp(rng.normal(0.0, 0.02, size=n_days))
    pressure = np.clip(pressure, 20.0, None)

    intervention = np.zeros(n_days, dtype=bool)
    intervention[intervention_days] = True

    return pd.DataFrame(
        {
            "well_id": well_id,
            "date": dates,
            "oil_production_m3": np.round(oil, 3),
            "gas_production_m3": np.round(gas, 3),
            "water_production_m3": np.round(water, 3),
            "pressure": np.round(pressure, 2),
            "choke_size": choke.astype(int),
            "downtime_hours": np.round(downtime, 1),
            "well_age_days": age_days,
            "intervention": intervention,
            "reservoir_type": reservoir_type,
            "expected_oil_m3": np.round(expected, 3),
            "is_anomaly": anomaly_type != "none",
            "anomaly_type": anomaly_type,
            "anomaly_event_id": anomaly_event,
        }
    )


def generate_well_history(config: SyntheticConfig | None = None) -> pd.DataFrame:
    """Generate the full synthetic panel: one row per well per day."""
    cfg = config or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
    reservoir_types = list(RESERVOIRS)

    frames = []
    for i in range(cfg.n_wells):
        well_id = f"W{i + 1:03d}"
        reservoir_type = str(rng.choice(reservoir_types))
        frames.append(_generate_well(rng, well_id, reservoir_type, dates))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["well_id", "date"]).reset_index(drop=True)


# Backwards-friendly alias.
generate_synthetic_data = generate_well_history


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic well production data.")
    parser.add_argument("--out", default="data/wells.csv", help="Output CSV path")
    parser.add_argument("--wells", type=int, default=80)
    parser.add_argument("--days", type=int, default=365 * 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-date", default="2022-01-01")
    args = parser.parse_args()

    cfg = SyntheticConfig(
        n_wells=args.wells, n_days=args.days, start_date=args.start_date, seed=args.seed
    )
    df = generate_well_history(cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_anom_events = df.loc[df["is_anomaly"], "anomaly_event_id"].nunique()
    print(
        f"Wrote {len(df):,} rows ({cfg.n_wells} wells x {cfg.n_days} days) "
        f"to {out}; {n_anom_events} anomaly events, "
        f"{int(df['intervention'].sum())} interventions."
    )


if __name__ == "__main__":
    main()

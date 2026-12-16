# WellCast — Oil well production forecasting and anomaly detection

> 🇪🇸 **Versión en español:** [README.es.md](README.es.md)

**WellCast** (*well* + *forecast*): a time-series pipeline that forecasts
each well's production 30 days ahead with calibrated intervals and detects
abnormally low production events, validated against injected anomalies
with ground truth.

**Question to answer:** How much will each well produce over the next
30 days, and which wells are producing below their expected behaviour?

## Data decision (confirmed)

We ruled out depending on an external real dataset (Kaggle/Zenodo/SPE):
besides not guaranteeing daily frequency per well or the brief's variables
(`pressure`, `choke_size`, `downtime_hours`, `intervention`), a real
dataset carries no anomaly labels, and without ground truth a detector's
correctness cannot be validated.

Instead, the data is **synthetic but physically plausible**
(`frp/synthetic.py`): 80 wells × 1460 days by default, reproducible by
seed. Each well is an **Arps** decline curve whose parameters
(`qi`, `Di`, `b`) depend on reservoir type (conventional, tight,
heavy oil), with:

- stepped choke changes that scale the rate,
- operational downtime (partial and total, `downtime_hours`),
- interventions that restart the decline segment with a boost,
- water cut growing with age and per-well GOR,
- pressure depleting with age,
- daily multiplicative AR(1) noise,
- **injected, labelled anomalies**: abrupt drops, gradual declines
  and intermittent failures.

Ground-truth columns (evaluation only, **never** as features):
`expected_oil_m3` (clean rate without anomaly or noise, but with choke,
uptime and interventions applied), `is_anomaly`, `anomaly_type`,
`anomaly_event_id`.

Known limitations: Arps with `b ≤ 1` (no long-term exponential switch),
simplified pressure (depletion + choke drawdown), no annual seasonality
(a well's production is not seasonal like retail sales; variability comes
from operations and noise).

## Usage

```bash
uv sync --extra dev
uv run pytest -q
uv run python -m frp.synthetic --out data/wells.csv --wells 80 --days 1460 --seed 42
```

## Rolling-origin backtest (`frp/backtest.py`)

For each well, origins are chosen every 30 days (from day 365, with a
minimum of 365 days of history), the next 30 days are forecast using
**only** the history up to the origin, and compared against reality.
No future leakage: models receive only the past oil series; labels are
joined afterwards, for scoring only.

Baselines included: `naive_last`, `moving_average_30`,
`moving_average_90`, `exp_smoothing_0.1`, `holt_damped`. Metrics
MAE / RMSE / **WAPE** (Σ|error| / Σ|actual|) per model, horizon and
well, with a double score: `all` (operational, includes unforeseeable
anomalies/downtime) and `clean` (excludes anomalous and full-downtime
days; the one used to rank models).

On the default dataset (80 wells × 1460 days, 36 origins/well),
clean-segment WAPE: exponential smoothing 0.099 <
moving average 30 0.100 < moving average 90 0.102 < naïve 0.125.
The flat baselines cluster tightly: that is the line to beat.

### Trend models

`HoltDamped` (damped trend, fixed parameters) is included in
`default_models()`; `ARIMAModel(p, d, q)` (statsmodels, refit per
origin, ~0.18 s/fit) is passed explicitly and compared on a common
subset of origins (step 90) due to computational cost.

Honest result: **neither beats the flat baselines** on clean WAPE.
Full scheme: exponential smoothing 0.099 < MA30 0.100 < MA90 0.102 <
damped Holt 0.103 < naïve 0.125. Common subset: same order, with
ARIMA(1,1,1) at 0.109, last among the serious models. Decline over
30 days is small next to daily noise and downtime (which contaminate
the estimated trend), and Arps decline decelerates against any linear
extrapolation. The base model for the anomaly detector is therefore
exponential smoothing.

### Uncertainty intervals (`frp/intervals.py`)

Prequentially calibrated prediction intervals: for each origin, model,
well and horizon, empirical quantiles of residuals from already-realised
earlier origins (minimum 10, levels 80% and 95%). No leakage: no future
residual enters its own calibration, and calibration uses all residuals
(including anomalies/downtime, which are not labelled in production).

Measured coverage (exponential smoothing): 80% level → 0.822 on the
`all` segment (0.840 on `clean`); 95% level → 0.925 on `all` (0.939 on
`clean`), with mean relative widths 0.36 / 0.67 respectively. The 95%
tails fall short against new anomalies, as expected from an empirical
calibration. `evaluate_intervals` reports coverage, mean/relative width
and the Winkler score per model, level and segment.

### Anomaly detector (`frp/detector.py`)

Robust one-step-ahead expectation per well: exponential smoothing over
uptime-normalised production, z-score against a MAD scale of past
residuals, alert when `z ≥ 2.5` and relative shortfall ≥ 20%. Alerted
days do not update the level (the model does not learn the anomaly it
must detect). Alerts are grouped into events (gaps ≤ 3 days,
persistence ≥ 3 days).

Validation against the injected ground truth: per-day precision 0.94;
per-event precision 0.98 / recall 0.57 (107 detected, 136 true);
estimated lost production with median ratio 0.97 vs. actual on matched
events. By type: abrupt 0.95 and intermittent 0.84 event recall, but
gradual 0.04 — the adaptive level absorbs slow drift day by day.
Natural next improvement: multiscale evidence (CUSUM / long windows)
or a structural decline baseline.

```python
import pandas as pd
from frp.backtest import run_backtest, summarize_by_model

df = pd.read_csv("data/wells.csv", parse_dates=["date"])
preds = run_backtest(df)                 # origins every 30 days, horizon 30
print(summarize_by_model(preds))
```

## Dashboard

```bash
uv sync --extra dev
uv run streamlit run streamlit_app.py
```

The app (`streamlit_app.py`, figures in `frp/visualization.py`) answers
the brief's question with: portfolio KPIs, history + 30-day forecast with
calibrated 80%/95% bands for the chosen well and model, actual vs.
detector-expected production with event spans, a ranking of wells by
estimated lost production, the rolling-origin backtest table, and total
daily production. The interface is bilingual: English by default; the
sidebar "Español" toggle switches text and chart labels to Spanish.
The pipeline (backtest + detector) is cached with `st.cache_data`
keyed on the CSV mtime; if `data/wells.csv` does not exist, it is
generated with the default configuration.

## Roadmap

1. ~~Validated synthetic generator~~
2. ~~Rolling-origin harness + baselines (naïve, MA, exponential smoothing)~~
3. ~~Trend models: damped Holt + ARIMA vs. baselines~~
   (did not beat the flat ones; see above). Optional pending: exogenous
   variables declaring future assumptions (choke persists, downtime 0).
4. ~~Validated prequential uncertainty intervals (80%/95%)~~
5. ~~Residual anomaly detector + event-level validation and
   lost production~~ (v1: excellent on abrupt/intermittent, weak on
   gradual; see above).
6. ~~Dashboard: history, 30-day forecast with intervals, anomaly
   ranking and expected-vs-actual comparison~~

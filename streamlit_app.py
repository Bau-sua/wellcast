"""Streamlit dashboard: well production forecasting and anomaly detection.

Run from the project root:

    uv run streamlit run streamlit_app.py

English is the default language; toggle "Español" in the sidebar to switch
the whole dashboard (UI text and chart labels) to Spanish.

Answers the brief question -- how much will each well produce in the next
30 days, and which wells are below expected behaviour -- with the
rolling-origin backtest models, prequentially calibrated intervals and
the residual-based detector built in earlier iterations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from frp.backtest import default_models, run_backtest, summarize_by_model
from frp.detector import detect_anomalies, detect_events, evaluate_detection
from frp.intervals import intervals_for_forecast
from frp.synthetic import SyntheticConfig, generate_well_history
from frp.visualization import detector_figure, forecast_figure, portfolio_figure

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "wells.csv"
HORIZON_DAYS = 30

TEXT: dict[str, dict[str, str]] = {
    "en": {
        "title": "WellCast — Well production forecasting",
        "caption": (
            "How much will each well produce in the next 30 days, and which "
            "wells are below their expected behaviour? Physically plausible "
            "synthetic data (Arps decline) with labelled anomalies for validation."
        ),
        "guide_title": "How to read this dashboard",
        "guide_left": """
                **Controls (sidebar)**
                Pick a well, a forecast model and how many days of history
                to show. The default model is exponential smoothing, the
                best clean-segment WAPE in the backtest.

                **Forecast and intervals**
                The red dashed line is the 30-day forecast made with the
                well's full history. The bands are prediction intervals
                calibrated from past forecast residuals: in the backtest,
                the 80% band contained the actual value 82% of days and
                the 95% band 93% of days (`all` segment). Wider band =
                more uncertainty, and the band widens by itself as the
                horizon grows. It is not a guarantee: a new anomaly can
                fall outside, and that is information too.

                **Expected vs actual (detector)**
                The green dotted line is the detector's *one-step-ahead*
                expectation: the smoothed level from previous days,
                adjusted for known downtime hours. It is **not** the
                30-day forecast. Red dots are alert days; shading marks
                detected events. Beware its known limitation: because it
                adapts daily, during a slow gradual decline the expected
                line chases the fall and the event may go undetected;
                during an abrupt drop the level freezes and the full
                gap shows.
                """,
        "guide_right": """
                **Anomaly ranking**
                Groups detected events per well (only events with at
                least 3 alert days) and sums the estimated lost
                production: for each day of the event,
                `max(expected − actual, 0)`. It is the detector's
                estimate, not the truth: it underestimates events
                detected late and excludes events the detector missed
                (in validation, the estimated/actual ratio had median
                0.97 on matched events).

                **Models table**
                Rolling-origin backtest metrics on the `clean` segment:
                days without a labelled anomaly or full downtime. It
                ranks models without the noise of unforeseeable events;
                the full operational (`all`) numbers live in the
                evaluation code.

                **Portfolio**
                Daily sum of production across all wells, with its
                7-day moving average to read the trend without daily noise.

                **Data**
                Plausible synthetic data (Arps decline + operations +
                injected anomalies). Labels exist only for validation;
                no model consumes them as input.
                """,
        "controls": "Controls",
        "well": "Well",
        "model": "Forecast model",
        "history_days": "Days of history to show",
        "kpi_wells": "Wells",
        "kpi_range": "Data range",
        "kpi_events": "Detected anomaly events",
        "kpi_lost": "Estimated lost production",
        "forecast_section": "30-day forecast — {well} ({reservoir})",
        "forecast_chart_title": "{well} ({model}) — history and 30-day forecast",
        "metric_expected_30d": "Expected production (30 days)",
        "metric_day1": "Day 1",
        "metric_day30": "Day 30",
        "detector_section": "Expected vs actual — anomaly detector",
        "detector_chart_title": "{well} — actual vs detector expectation",
        "detector_caption": (
            "Detector event precision: {precision:.2f} · Event recall: "
            "{recall:.2f} · Slow gradual declines are its known limitation."
        ),
        "ranking_section": "Ranking of wells with anomalies (estimated lost production)",
        "ranking_empty": "No events detected with the current parameters.",
        "rank_well": "Well",
        "rank_events": "Events",
        "rank_lost": "Estimated lost (m³)",
        "rank_last": "Last event",
        "rank_alert_days": "Alert days",
        "models_section": "Models — rolling-origin backtest (clean segment)",
        "portfolio_section": "Total portfolio production",
        "footer": (
            "Pipeline: leak-controlled rolling-origin forecasts → "
            "prequentially calibrated intervals → robust residual detector. "
            "Synthetic study data; anomaly labels are used only for "
            "validation, never as model inputs."
        ),
    },
    "es": {
        "title": "WellCast — Pronóstico de producción de pozos",
        "caption": (
            "¿Cuánto producirá cada pozo en los próximos 30 días y cuáles "
            "están por debajo de su comportamiento esperado? Datos sintéticos "
            "plausibles (declinación de Arps) con anomalías etiquetadas para validación."
        ),
        "guide_title": "Cómo leer este dashboard",
        "guide_left": """
                **Controles (barra lateral)**
                Elegí pozo, modelo de forecast y cuántos días de histórico
                mostrar. El modelo por defecto es exponential smoothing,
                el de mejor WAPE limpio en el backtest.

                **Forecast e intervalos**
                La línea roja punteada es el forecast a 30 días hecho con
                toda la historia del pozo. Las bandas son intervalos de
                predicción calibrados con residuos de forecasts pasados:
                en el backtest, la banda del 80 % contuvo el valor real el
                82 % de los días y la del 95 %, el 93 % (segmento `all`).
                Banda más ancha = más incertidumbre, y se ensancha sola a
                medida que crece el horizonte. No es una garantía: una
                anomalía nueva puede caer fuera, y eso también es información.

                **Esperado vs. real (detector)**
                La línea verde punteada es la expectativa *one-step-ahead*
                del detector: el nivel suavizado de días anteriores,
                ajustado por las horas de parada conocidas. **No** es el
                forecast a 30 días. Los puntos rojos son días en alerta y
                el sombreado, los eventos detectados. Ojo con su limitación
                conocida: como se adapta a diario, ante una caída lenta y
                gradual el esperado persigue la baja y el evento puede no
                detectarse; ante una caída abrupta el nivel se congela y la
                brecha se ve entera.
                """,
        "guide_right": """
                **Ranking de anomalías**
                Agrupa los eventos detectados por pozo (solo eventos con al
                menos 3 días de alerta) y suma la producción perdida
                estimada: para cada día del evento,
                `max(esperado − real, 0)`. Es una estimación del detector,
                no el valor verdadero: subestima en eventos detectados
                tarde y no cuenta los eventos que el detector no vio
                (en validación, el ratio estimado/real tuvo mediana 0.97
                en los eventos matcheados).

                **Tabla de modelos**
                Métricas del backtest rolling-origin en el segmento
                `clean`: días sin anomalía etiquetada ni parada total.
                Sirve para rankear modelos sin ruido de eventos
                imprevisibles; el número operativo completo (`all`) está
                en el código de evaluación.

                **Portfolio**
                Suma diaria de producción de todos los pozos, con su media
                móvil de 7 días para leer la tendencia sin el ruido diario.

                **Datos**
                Sintéticos plausibles (declinación de Arps + operación +
                anomalías inyectadas). Las etiquetas existen solo para
                validar; ningún modelo las usa como entrada.
                """,
        "controls": "Controles",
        "well": "Pozo",
        "model": "Modelo de forecast",
        "history_days": "Días de histórico a mostrar",
        "kpi_wells": "Pozos",
        "kpi_range": "Rango de datos",
        "kpi_events": "Eventos anómalos detectados",
        "kpi_lost": "Producción perdida estimada",
        "forecast_section": "Forecast a 30 días — {well} ({reservoir})",
        "forecast_chart_title": "{well} ({model}) — histórico y forecast 30 días",
        "metric_expected_30d": "Producción esperada 30 días",
        "metric_day1": "Primer día",
        "metric_day30": "Día 30",
        "detector_section": "Esperado vs. real — detector de anomalías",
        "detector_chart_title": "{well} — real vs. esperado por el detector",
        "detector_caption": (
            "Precisión por evento del detector: {precision:.2f} · "
            "Recall por evento: {recall:.2f} · "
            "Las declinaciones graduales lentas son su limitación conocida."
        ),
        "ranking_section": "Ranking de pozos con anomalías (pérdida estimada)",
        "ranking_empty": "Sin eventos detectados con los parámetros actuales.",
        "rank_well": "Pozo",
        "rank_events": "Eventos",
        "rank_lost": "Pérdida estimada (m³)",
        "rank_last": "Último evento",
        "rank_alert_days": "Días en alerta",
        "models_section": "Modelos — backtest rolling-origin (segmento clean)",
        "portfolio_section": "Producción total del portfolio",
        "footer": (
            "Pipeline: forecast rolling-origin con fuga controlada → "
            "intervalos prequentiales calibrados → detector robusto sobre "
            "residuos. Datos sintéticos de estudio; las etiquetas de "
            "anomalía se usan solo para validar, nunca como entrada de los modelos."
        ),
    },
}


@st.cache_data(show_spinner="Loading well data...")
def load_data(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        df = generate_well_history(SyntheticConfig())
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
        except OSError:
            pass  # read-only filesystem (e.g. some deployments): use memory
        return df
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(show_spinner="Computing rolling-origin backtest (once)...")
def compute_backtest(path_str: str, mtime: float):
    df = load_data(path_str)
    preds = run_backtest(df)
    return preds, summarize_by_model(preds)


@st.cache_data(show_spinner="Running anomaly detector (once)...")
def compute_detector(path_str: str, mtime: float):
    df = load_data(path_str)
    daily = detect_anomalies(df)
    events = detect_events(daily)
    metrics = evaluate_detection(daily, events)
    return daily, events, metrics


def main() -> None:
    st.set_page_config(
        page_title="WellCast — Well production forecasting / Pronóstico de pozos",
        layout="wide",
    )
    show_spanish = st.sidebar.toggle(
        "Español",
        value=False,
        help="Switch the dashboard to Spanish / Cambiar el dashboard a español",
    )
    lang = "es" if show_spanish else "en"
    t = TEXT[lang]

    st.title(t["title"])
    st.caption(t["caption"])

    with st.expander(t["guide_title"], expanded=False):
        guide_left, guide_right = st.columns(2)
        with guide_left:
            st.markdown(t["guide_left"])
        with guide_right:
            st.markdown(t["guide_right"])

    df = load_data(str(DATA_PATH))
    mtime = DATA_PATH.stat().st_mtime if DATA_PATH.exists() else 0.0
    preds, summary = compute_backtest(str(DATA_PATH), mtime)
    daily, events, det_metrics = compute_detector(str(DATA_PATH), mtime)

    models_by_name = {m.name: m for m in default_models()}
    wells = sorted(df["well_id"].unique())
    default_model_idx = (
        list(models_by_name).index("exp_smoothing_0.1")
        if "exp_smoothing_0.1" in models_by_name
        else 0
    )

    with st.sidebar:
        st.header(t["controls"])
        selected_well = st.selectbox(t["well"], wells, index=0)
        selected_model_name = st.selectbox(
            t["model"], list(models_by_name), index=default_model_idx
        )
        history_days = st.slider(
            t["history_days"], min_value=180, max_value=1460,
            value=365, step=15,
        )

    well_df = df[df["well_id"] == selected_well].sort_values("date")
    reservoir = well_df["reservoir_type"].iloc[0]

    total_lost = float(events["estimated_lost_m3"].sum()) if not events.empty else 0.0
    kpi = st.columns(4)
    kpi[0].metric(t["kpi_wells"], f"{df['well_id'].nunique()}")
    kpi[1].metric(
        t["kpi_range"],
        f"{df['date'].min().date()} → {df['date'].max().date()}",
    )
    kpi[2].metric(t["kpi_events"], f"{len(events)}")
    kpi[3].metric(t["kpi_lost"], f"{total_lost:,.0f} m³")

    st.divider()
    st.subheader(t["forecast_section"].format(well=selected_well, reservoir=reservoir))

    history_series = pd.Series(
        well_df["oil_production_m3"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(well_df["date"]),
    )
    model = models_by_name[selected_model_name]
    y_pred = np.clip(
        np.asarray(model.fit_predict(history_series, HORIZON_DAYS), dtype=float),
        0.0,
        None,
    )
    future = pd.DataFrame(
        {
            "forecast_date": pd.date_range(
                well_df["date"].max() + pd.Timedelta(days=1),
                periods=HORIZON_DAYS,
                freq="D",
            ),
            "horizon": np.arange(1, HORIZON_DAYS + 1),
            "y_pred": y_pred,
        }
    )
    # Every backtest window ends on or before the data end date, so all of
    # these residuals are realised relative to a forecast made today.
    calibration = preds[
        (preds["model"] == selected_model_name)
        & (preds["well_id"] == selected_well)
    ].assign(residual=lambda d: d["y_true"] - d["y_pred"])
    future = intervals_for_forecast(future, calibration, levels=(0.8, 0.95))

    st.plotly_chart(
        forecast_figure(
            well_df.tail(history_days),
            future,
            title=t["forecast_chart_title"].format(
                well=selected_well, model=selected_model_name
            ),
            lang=lang,
        )
    )
    fc = st.columns(3)
    fc[0].metric(t["metric_expected_30d"], f"{future['y_pred'].sum():,.0f} m³")
    fc[1].metric(t["metric_day1"], f"{future['y_pred'].iloc[0]:,.1f} m³/d")
    fc[2].metric(t["metric_day30"], f"{future['y_pred'].iloc[-1]:,.1f} m³/d")

    st.divider()
    st.subheader(t["detector_section"])
    daily_well = daily[daily["well_id"] == selected_well].sort_values("date")
    events_well = (
        events[events["well_id"] == selected_well] if not events.empty else events
    )
    st.plotly_chart(
        detector_figure(
            daily_well.tail(history_days),
            events_well,
            title=t["detector_chart_title"].format(well=selected_well),
            lang=lang,
        )
    )
    st.caption(
        t["detector_caption"].format(
            precision=det_metrics["event_precision"],
            recall=det_metrics["event_recall"],
        )
    )

    st.divider()
    st.subheader(t["ranking_section"])
    if events.empty:
        st.info(t["ranking_empty"])
    else:
        ranking = (
            events.groupby("well_id")
            .agg(
                eventos=("event_id", "size"),
                perdida_estimada_m3=("estimated_lost_m3", "sum"),
                ultimo_evento=("end_date", "max"),
                dias_en_alerta=("n_alert_days", "sum"),
            )
            .sort_values("perdida_estimada_m3", ascending=False)
            .reset_index()
            .rename(
                columns={
                    "well_id": t["rank_well"],
                    "eventos": t["rank_events"],
                    "perdida_estimada_m3": t["rank_lost"],
                    "ultimo_evento": t["rank_last"],
                    "dias_en_alerta": t["rank_alert_days"],
                }
            )
        )
        st.dataframe(ranking, hide_index=True)

    st.divider()
    st.subheader(t["models_section"])
    clean_summary = summary[summary["segment"] == "clean"].round(4)
    st.dataframe(clean_summary, hide_index=True)

    st.subheader(t["portfolio_section"])
    portfolio = (
        df.groupby("date", as_index=False)["oil_production_m3"]
        .sum()
        .rename(columns={"oil_production_m3": "total_oil"})
    )
    portfolio["rolling_7d"] = portfolio["total_oil"].rolling(7, min_periods=1).mean()
    st.plotly_chart(portfolio_figure(portfolio, lang=lang))

    st.caption(t["footer"])


if __name__ == "__main__":
    main()

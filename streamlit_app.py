"""Streamlit dashboard: well production forecast and anomaly detection.

Run from the project root:

    uv run streamlit run streamlit_app.py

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


@st.cache_data(show_spinner="Cargando datos de pozos...")
def load_data(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_well_history(SyntheticConfig()).to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(show_spinner="Calculando backtest rolling-origin (una vez)...")
def compute_backtest(path_str: str, mtime: float):
    df = load_data(path_str)
    preds = run_backtest(df)
    return preds, summarize_by_model(preds)


@st.cache_data(show_spinner="Corriendo el detector de anomalías (una vez)...")
def compute_detector(path_str: str, mtime: float):
    df = load_data(path_str)
    daily = detect_anomalies(df)
    events = detect_events(daily)
    metrics = evaluate_detection(daily, events)
    return daily, events, metrics


def main() -> None:
    st.set_page_config(page_title="frp — Forecasting de pozos", layout="wide")
    st.title("Forecasting de producción de pozos")
    st.caption(
        "¿Cuánto producirá cada pozo en los próximos 30 días y cuáles están "
        "por debajo de su comportamiento esperado? Datos sintéticos plausibles "
        "(declinación de Arps) con anomalías etiquetadas para validación."
    )

    with st.expander("Cómo leer este dashboard", expanded=False):
        guide_left, guide_right = st.columns(2)
        with guide_left:
            st.markdown(
                """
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
                """
            )
        with guide_right:
            st.markdown(
                """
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
                """
            )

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
        st.header("Controles")
        selected_well = st.selectbox("Pozo", wells, index=0)
        selected_model_name = st.selectbox(
            "Modelo de forecast", list(models_by_name), index=default_model_idx
        )
        history_days = st.slider(
            "Días de histórico a mostrar", min_value=180, max_value=1460,
            value=365, step=15,
        )

    well_df = df[df["well_id"] == selected_well].sort_values("date")
    reservoir = well_df["reservoir_type"].iloc[0]

    total_lost = float(events["estimated_lost_m3"].sum()) if not events.empty else 0.0
    kpi = st.columns(4)
    kpi[0].metric("Pozos", f"{df['well_id'].nunique()}")
    kpi[1].metric(
        "Rango de datos",
        f"{df['date'].min().date()} → {df['date'].max().date()}",
    )
    kpi[2].metric("Eventos anómalos detectados", f"{len(events)}")
    kpi[3].metric("Producción perdida estimada", f"{total_lost:,.0f} m³")

    st.divider()
    st.subheader(f"Forecast a 30 días — {selected_well} ({reservoir})")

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
            title=f"{selected_well} ({selected_model_name}) — histórico y forecast 30 días",
        )
    )
    fc = st.columns(3)
    fc[0].metric("Producción esperada 30 días", f"{future['y_pred'].sum():,.0f} m³")
    fc[1].metric("Primer día", f"{future['y_pred'].iloc[0]:,.1f} m³/d")
    fc[2].metric("Día 30", f"{future['y_pred'].iloc[-1]:,.1f} m³/d")

    st.divider()
    st.subheader("Esperado vs. real — detector de anomalías")
    daily_well = daily[daily["well_id"] == selected_well].sort_values("date")
    events_well = (
        events[events["well_id"] == selected_well] if not events.empty else events
    )
    st.plotly_chart(
        detector_figure(
            daily_well.tail(history_days),
            events_well,
            title=f"{selected_well} — real vs. esperado por el detector",
        )
    )
    st.caption(
        f"Precisión por evento del detector: {det_metrics['event_precision']:.2f} · "
        f"Recall por evento: {det_metrics['event_recall']:.2f} · "
        "Las declinaciones graduales lentas son su limitación conocida."
    )

    st.divider()
    st.subheader("Ranking de pozos con anomalías (pérdida estimada)")
    if events.empty:
        st.info("Sin eventos detectados con los parámetros actuales.")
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
                    "well_id": "Pozo",
                    "eventos": "Eventos",
                    "perdida_estimada_m3": "Pérdida estimada (m³)",
                    "ultimo_evento": "Último evento",
                    "dias_en_alerta": "Días en alerta",
                }
            )
        )
        st.dataframe(ranking, hide_index=True)

    st.divider()
    st.subheader("Modelos — backtest rolling-origin (segmento clean)")
    clean_summary = summary[summary["segment"] == "clean"].round(4)
    st.dataframe(clean_summary, hide_index=True)

    st.subheader("Producción total del portfolio")
    portfolio = (
        df.groupby("date", as_index=False)["oil_production_m3"]
        .sum()
        .rename(columns={"oil_production_m3": "total_oil"})
    )
    portfolio["rolling_7d"] = portfolio["total_oil"].rolling(7, min_periods=1).mean()
    st.plotly_chart(portfolio_figure(portfolio))

    st.caption(
        "Pipeline: forecast rolling-origin con fuga controlada → intervalos "
        "prequentiales calibrados → detector robusto sobre residuos. "
        "Datos sintéticos de estudio; las etiquetas de anomalía se usan solo "
        "para validar, nunca como entrada de los modelos."
    )


if __name__ == "__main__":
    main()

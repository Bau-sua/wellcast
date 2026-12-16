# WellCast — Forecasting de producción de pozos y detección de anomalías

> 🇬🇧 **English version:** [README.md](README.md)

**WellCast** (*well* + *forecast*): pipeline de series temporales que
pronostica la producción de cada pozo a 30 días con intervalos calibrados y
detecta eventos de producción anormalmente baja, validado contra anomalías
inyectadas con ground truth.

**Pregunta a responder:** ¿cuánto producirá cada pozo durante los próximos
30 días y cuáles están produciendo por debajo de su comportamiento esperado?

## Decisión de datos (confirmada)

Se descartó depender de un dataset real externo (Kaggle/Zenodo/SPE): además
de no garantizar frecuencia diaria por pozo ni las variables del brief
(`pressure`, `choke_size`, `downtime_hours`, `intervention`), un dataset real
no trae etiquetas de anomalía, y sin ground truth no se puede validar si un
detector funciona.

En su lugar, los datos son **sintéticos pero físicamente plausibles**
(`frp/synthetic.py`): 80 pozos × 1460 días por defecto, reproducibles por
seed. Cada pozo es una curva de declinación **Arps** cuyos parámetros
(`qi`, `Di`, `b`) dependen del tipo de reservorio (convencional, tight,
heavy oil), con:

- choke que cambia de forma escalonada y escala la tasa,
- paradas operativas (parciales y totales, `downtime_hours`),
- intervenciones que reinician el segmento de declinación con un boost,
- water cut creciente con la edad y GOR por pozo,
- presión que se depleciona con la edad,
- ruido multiplicativo AR(1) diario,
- **anomalías inyectadas y etiquetadas**: caídas abruptas, declinaciones
  graduales e intermitencias.

Columnas de ground truth (solo para evaluación, **nunca** como features):
`expected_oil_m3` (tasa limpia sin anomalía ni ruido, pero con choke,
uptime e intervenciones aplicados), `is_anomaly`, `anomaly_type`,
`anomaly_event_id`.

Limitaciones conocidas: Arps con `b ≤ 1` (sin switch a exponencial a largo
plazo), presión simplificada (depleción + drawdown por choke), sin
estacionalidad anual (la producción de un pozo no es estacional como una
venta retail; la variabilidad viene de operación y ruido).

## Uso

```bash
uv sync --extra dev
uv run pytest -q
uv run python -m frp.synthetic --out data/wells.csv --wells 80 --days 1460 --seed 42
```

## Backtest rolling-origin (`frp/backtest.py`)

Para cada pozo se eligen orígenes cada 30 días (desde el día 365, con
historial mínimo de 365 días), se pronostican los próximos 30 días usando
**solo** la historia hasta el origen, y se comparan contra lo real.
Sin fuga de futuro: los modelos reciben únicamente la serie pasada de
petróleo; las etiquetas solo se unen después, para puntuar.

Baselines incluidos: `naive_last`, `moving_average_30`,
`moving_average_90`, `exp_smoothing_0.1`, `holt_damped`. Métricas MAE / RMSE / **WAPE**
(Σ|error| / Σ|real|) por modelo, por horizonte y por pozo, con doble
score: `all` (operativo, incluye anomalías/paradas imprevisibles) y
`clean` (excluye días anómalos y de parada total; es el que sirve para
rankear modelos).

Sobre el dataset por defecto (80 pozos × 1460 días, 36 orígenes/pozo),
WAPE en segmento `clean`: exponential smoothing 0.099 <
moving average 30 0.100 < moving average 90 0.102 < naïve 0.125.
Las baselines planas quedan muy juntas: esa es la línea a batir.

### Modelos con tendencia

`HoltDamped` (tendencia amortiguada, parámetros fijos) se incluye en
`default_models()`; `ARIMAModel(p, d, q)` (statsmodels, refit por origen,
~0.18 s/fit) se pasa explícitamente y se compara sobre un subconjunto
común de orígenes (paso 90) por costo computacional.

Resultado honesto: **ninguno bate a las baselines planas** en WAPE clean.
Esquema completo: exponential smoothing 0.099 < MA30 0.100 < MA90 0.102 <
Holt amortiguado 0.103 < naïve 0.125. Subconjunto común: idem orden con
ARIMA(1,1,1) en 0.109, último entre los serios. La declinación a 30 días es
chica frente al ruido diario y a las paradas (que contaminan la tendencia
estimada), y la declinación de Arps se desacelera frente a cualquier
extrapolación lineal. El modelo base para el detector de anomalías es por
lo tanto exponential smoothing.

### Intervalos de incertidumbre (`frp/intervals.py`)

Intervalos de predicción calibrados de forma prequential: para cada
origen, modelo, pozo y horizonte, cuantiles empíricos de los residuos de
orígenes anteriores ya realizados (mínimo 10, niveles 80 % y 95 %). Sin
fuga: ningún residuo futuro entra en su propia calibración, y se calibra
con todos los residuos (incluidas anomalías/paradas, que en producción no
vienen etiquetadas).

Cobertura medida (exponential smoothing): nivel 80 % → 0.822 en segmento
`all` (0.840 en `clean`); nivel 95 % → 0.925 en `all` (0.939 en `clean`),
con ancho relativo medio 0.36 / 0.67 respectivamente. Las colas del 95 %
quedan cortas ante anomalías nuevas, como se espera de una calibración
empírica. `evaluate_intervals` reporta cobertura, ancho medio/relativo e
índice de Winkler por modelo, nivel y segmento.

### Detector de anomalías (`frp/detector.py`)

Expectativa one-step-ahead robusta por pozo: exponential smoothing sobre
producción normalizada por uptime, z-score contra escala MAD de residuos
pasados, alerta si `z ≥ 2.5` y faltante relativo ≥ 20 %. Los días alertados
no actualizan el nivel (el modelo no aprende la anomalía que debe detectar).
Alertas agrupadas en eventos (huecos ≤ 3 días, persistencia ≥ 3 días).

Validación contra el ground truth inyectado: precisión por día 0.94;
por evento precisión 0.98 / recall 0.57 (107 detectados, 136 reales);
pérdida estimada con ratio mediana 0.97 vs. real en eventos matcheados.
Por tipo: abruptas 0.95 e intermitentes 0.84 de recall por evento, pero
graduales 0.04 — el nivel adaptativo absorbe la deriva lenta día a día.
Mejora natural siguiente: evidencia multiescala (CUSUM / ventanas largas)
o baseline estructural de declinación.

```python
import pandas as pd
from frp.backtest import run_backtest, summarize_by_model

df = pd.read_csv("data/wells.csv", parse_dates=["date"])
preds = run_backtest(df)                 # orígenes cada 30 días, horizonte 30
print(summarize_by_model(preds))
```

## Dashboard

```bash
uv sync --extra dev
uv run streamlit run streamlit_app.py
```

La app (`streamlit_app.py`, figuras en `frp/visualization.py`) responde la
pregunta del brief con: KPIs del portfolio, histórico + forecast a 30 días
con bandas calibradas 80 %/95 % del pozo y modelo elegidos, producción real
vs. esperada por el detector con spans de eventos, ranking de pozos por
producción perdida estimada, tabla del backtest rolling-origin y
producción total diaria. La interfaz es bilingüe: inglés por defecto; el
toggle «Español» de la sidebar cambia textos y etiquetas de gráficos a
español. El pipeline (backtest + detector) se cachea con
`st.cache_data` keyed por el mtime del CSV; si no existe `data/wells.csv`,
se genera con la configuración por defecto.

## Roadmap

1. ~~Generador sintético validado~~
2. ~~Harness rolling-origin + baselines (naïve, MA, exponential smoothing)~~
3. ~~Modelos con tendencia: Holt amortiguado + ARIMA vs. baselines~~
   (no superaron a las planas; ver arriba). Pendiente opcional: exógenas
   declarando supuestos de futuro (choke persiste, downtime 0).
4. ~~Intervalos de incertidumbre prequential (80 %/95 %) validados~~
5. ~~Detector de anomalías sobre residuos + validación por evento y
   producción perdida~~ (v1: excelentes abruptas/intermitentes, débiles
   graduales; ver arriba).
6. ~~Dashboard: histórico, forecast 30 días con intervalos, ranking de
   anomalías y comparación esperado vs. real~~

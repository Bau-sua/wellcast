import numpy as np
import pandas as pd
import pytest

from frp.synthetic import SyntheticConfig, generate_well_history

EXPECTED_COLUMNS = [
    "well_id",
    "date",
    "oil_production_m3",
    "gas_production_m3",
    "water_production_m3",
    "pressure",
    "choke_size",
    "downtime_hours",
    "well_age_days",
    "intervention",
    "reservoir_type",
    "expected_oil_m3",
    "is_anomaly",
    "anomaly_type",
    "anomaly_event_id",
]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return generate_well_history(SyntheticConfig(n_wells=6, n_days=730, seed=7))


def test_shape_and_columns(df: pd.DataFrame) -> None:
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 6 * 730
    assert df["well_id"].nunique() == 6


def test_daily_continuity_per_well(df: pd.DataFrame) -> None:
    for _, well in df.groupby("well_id"):
        diffs = well["date"].diff().dropna()
        assert (diffs == pd.Timedelta(days=1)).all()
        assert well["well_age_days"].is_monotonic_increasing


def test_reproducible_same_seed_different_seed_differs() -> None:
    cfg = SyntheticConfig(n_wells=3, n_days=365, seed=123)
    a = generate_well_history(cfg)
    b = generate_well_history(cfg)
    pd.testing.assert_frame_equal(a, b)

    c = generate_well_history(SyntheticConfig(n_wells=3, n_days=365, seed=124))
    assert not np.allclose(a["oil_production_m3"], c["oil_production_m3"])


def test_no_negatives_and_oil_zero_only_on_full_downtime(df: pd.DataFrame) -> None:
    for col in ("oil_production_m3", "gas_production_m3", "water_production_m3"):
        assert (df[col] >= 0).all(), col
    assert (df["downtime_hours"].between(0, 24)).all()
    zero_oil = df["oil_production_m3"] == 0
    assert (df.loc[zero_oil, "downtime_hours"] == 24).all()
    assert (df.loc[df["downtime_hours"] == 24, "oil_production_m3"] == 0).all()


def test_gas_and_water_positive_when_oil_positive(df: pd.DataFrame) -> None:
    producing = df["oil_production_m3"] > 0
    assert (df.loc[producing, "gas_production_m3"] > 0).all()
    assert (df.loc[producing, "water_production_m3"] > 0).all()


def test_anomalies_labelled_and_below_expected(df: pd.DataFrame) -> None:
    assert df["is_anomaly"].any(), "expected at least one injected anomaly"
    labels = df.loc[df["is_anomaly"], "anomaly_type"]
    assert set(labels.unique()) <= {"abrupt_drop", "gradual_decline", "intermittent"}
    assert df.loc[df["is_anomaly"], "anomaly_event_id"].str.len().gt(0).all()
    assert not df.loc[~df["is_anomaly"], "anomaly_type"].ne("none").any()

    anomalous = df.loc[df["is_anomaly"] & (df["downtime_hours"] < 24)]
    ratio = anomalous["oil_production_m3"] / anomalous["expected_oil_m3"]
    # Injected anomalies must actually depress production vs clean expectation.
    assert ratio.median() < 0.85


def test_overall_decline(df: pd.DataFrame) -> None:
    clean = df.loc[~df["is_anomaly"] & (df["downtime_hours"] < 24)]
    first_year = clean[clean["date"] < clean["date"].min() + pd.Timedelta(days=365)]
    last_year = clean[clean["date"] >= clean["date"].max() - pd.Timedelta(days=365)]
    assert last_year["oil_production_m3"].median() < first_year["oil_production_m3"].median()


def test_interventions_and_reservoir_types_present(df: pd.DataFrame) -> None:
    assert df["intervention"].any()
    assert set(df["reservoir_type"].unique()) <= {
        "conventional",
        "tight",
        "heavy_oil",
    }


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        SyntheticConfig(n_wells=0)
    with pytest.raises(ValueError):
        SyntheticConfig(n_days=10)

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from aquawatch.core.assess import assess_one
from aquawatch.core.columns import column_map, normalize_name, resolve_column
from aquawatch.core.complete import complete_values
from aquawatch.core.db import MarineDB
from aquawatch.core.forecast import forecast_next
from aquawatch.core.rules import assess_rules, level_for
from aquawatch.core.qc import check_values
from train.evaluate import build_report, evaluate_augmented

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB = MarineDB(DATA / "vibe_pack" / "marine_dss.db")
COLS = column_map()


@pytest.mark.parametrize("name,code", [
    ("Độ mặn", "salinity"),
    ("Nhiệt độ nước biển", "temp_water"),
    ("Độ trong", "transparency"),
    ("Độ kiềm", "alkalinity"),
    ("Tổng chất rắn lơ lửng (TSS)", "tss"),
])
def test_accent_safe_explicit_column_mapping(name, code):
    assert normalize_name(name)
    assert resolve_column(name, COLS) == code


@pytest.mark.parametrize("species,value,level", [
    ("oyster", 5, "very_suitable"),
    ("oyster", 4.99, "suitable"),
    ("oyster", 3, "suitable"),
    ("oyster", 2.99, "very_unsuitable"),
    ("oyster", 8, "suitable"),
    ("oyster", 8.01, "very_unsuitable"),
    ("cobia", 6, "suitable"),
    ("cobia", 6.01, "very_suitable"),
    ("cobia", 8, "very_unsuitable"),
])
def test_db_rule_boundaries(species, value, level):
    do = next(c for c in DB.criteria(species) if c["code"] == "do")
    assert level_for(value, do["ranges"])[0] == level


def _all_very_suitable(species):
    values = {}
    for criterion in DB.criteria(species):
        interval = next(r for r in criterion["ranges"] if r["level"] == "very_suitable")
        lo, hi = interval["min_value"], interval["max_value"]
        value = ((lo + hi)/2 if lo is not None and hi is not None else
                 hi - 1e-4 if hi is not None else lo + 1e-4 if lo is not None else 1.0)
        values[criterion["code"]] = {"value": value, "source_tag": "sensor"}
    return values


@pytest.mark.parametrize("species,code,level", [
    ("oyster", "do", "red"), ("cobia", "do", "red"),
    ("oyster", "h2s", "yellow"), ("cobia", "cn", "yellow"),
])
def test_species_overrides_cannot_be_hidden(species, code, level):
    values = _all_very_suitable(species)
    criterion = next(c for c in DB.criteria(species) if c["code"] == code)
    bad = next(r for r in criterion["ranges"] if r["level"] == "very_unsuitable")
    value = bad["max_value"] - 0.01 if bad["max_value"] is not None else bad["min_value"] + 0.01
    values[code] = {"value": value, "source_tag": "sensor"}
    result = assess_rules(values, DB.criteria(species), DB.scoring_config())
    assert result["final_level"] == level
    assert result["overrides_applied"][0]["code"] == code


@pytest.mark.parametrize("species,code,value", [
    ("oyster", "do", 1), ("oyster", "ph", 5), ("oyster", "ph", 10),
    ("oyster", "temp_water", 10), ("oyster", "temp_water", 38),
    ("oyster", "salinity", 2), ("oyster", "salinity", 45),
    ("cobia", "do", 1), ("cobia", "ph", 5), ("cobia", "ph", 10),
    ("cobia", "temp_water", 10), ("cobia", "temp_water", 38),
    ("cobia", "salinity", 2), ("cobia", "salinity", 45),
])
def test_critical_sensor_exceedance_is_red(species, code, value):
    values = _all_very_suitable(species)
    values[code] = {"value": float(value), "source_tag": "sensor"}
    result = assess_rules(values, DB.criteria(species), DB.scoring_config())
    assert result["final_level"] == "red"
    assert result["overrides_applied"][0]["code"] == code


def test_missing_values_are_not_filled_with_training_medians():
    result = complete_values(DB, "oyster", "vandon_daily",
        {"do": 6.0, "ph": 7.5, "temp_water": 25, "tss": 10},
        station_code="unknown-station", when=datetime(2024, 1, 1))
    assert result["h2s"]["source_tag"] == "missing"
    assert result["alkalinity"]["source_tag"] == "missing"
    assessed = assess_rules(result, DB.criteria("oyster"), DB.scoring_config())
    assert 0 < assessed["coverage"] < 1


def test_bad_measurement_rejects_assessment():
    result = assess_one(DB, "oyster", "vandon_daily", {"ph": 15.0})
    assert result["sensor_fault"] is True
    assert result["final_level"] == "gray"


def test_hk_sediment_chemistry_never_becomes_water_prior():
    result = complete_values(DB, "oyster", "device_slide20", {},
        station_code="SM1", when=datetime(2024, 1, 1))
    assert result["cod"]["source_tag"] == "missing"
    assert result["zn"]["source_tag"] == "missing"


def test_replay_forecast_is_named_next_observation_not_hours():
    history = [{"ts": "2024-01-01T00:00:00", "do": 6.0},
               {"ts": "2024-02-10T00:00:00", "do": 5.5}]
    result = forecast_next(history, ["do"])
    assert result["horizon_label"] == "mẫu kế tiếp"
    assert result["variables"][0]["value"] == 5.5
    assert result["median_gap_seconds"] if "median_gap_seconds" in result else result["status"] == "baseline_only"


def test_rule_reconstruction_matches_all_independent_augment_rows():
    results = evaluate_augmented(DB, DATA)
    for species in ("oyster", "cobia"):
        assert results[species]["rows"] == 10000
        assert results[species]["score_max_abs_error"] < 1e-6
        assert results[species]["label_accuracy"] == 1.0


def test_report_discloses_absent_real_time_series():
    report = build_report(DATA, DB.path)
    assert "data/vandon_daily.csv" in report["known_absent_data"]
    assert report["forecast_baseline"]["horizon_label"] == "mẫu kế tiếp"

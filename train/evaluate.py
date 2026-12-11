"""Evidence report: rule reconstruction, HK holdout and honest time-step baselines."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from aquawatch.core.columns import column_map, resolve_column
from aquawatch.core.db import MarineDB, default_data_dir
from aquawatch.core.rules import assess_rules


def class_from_label(label: Any) -> str | None:
    if label is None or pd.isna(label):
        return None
    text = str(label).strip().casefold()
    if "rất không phù hợp" in text or "không nuôi được" in text or "không phù hợp" in text:
        return "very_unsuitable"
    if "trung tính" in text or text == "phù hợp":
        return "suitable"
    if "rất phù hợp" in text or "nuôi được" in text:
        return "very_suitable"
    return None


def _values_from_row(row: pd.Series, mapping: dict[str, str], known: set[str]) -> dict[str, dict[str, Any]]:
    values = {}
    for header, raw in row.items():
        code = resolve_column(str(header), mapping)
        if code not in known:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values[code] = {"value": value, "source_tag": "sensor"}
    return values


def evaluate_augmented(db: MarineDB, data_dir: Path) -> dict[str, Any]:
    results = {}
    mapping = column_map()
    for species, folder in (("oyster", "hàu"), ("cobia", "cá giò")):
        path = data_dir / folder / "data_aug_full_rule_50k_test.csv"
        if not path.exists():
            results[species] = {"status": "missing test data", "path": path.name}
            continue
        frame = pd.read_csv(path, low_memory=False)
        criteria = db.criteria(species)
        known = {c["code"] for c in criteria}
        errors, correct, count = [], 0, 0
        for _, row in frame.iterrows():
            values = _values_from_row(row, mapping, known)
            got = assess_rules(values, criteria, db.scoring_config())
            try:
                expected = float(row["score_overall"])
            except (KeyError, TypeError, ValueError):
                continue
            if got["rule_score"] is None:
                continue
            errors.append(abs(got["rule_score"] - expected))
            correct += got["rule_label"] == class_from_label(row.get("label3"))
            count += 1
        results[species] = {"rows": count, "score_max_abs_error": max(errors) if errors else None,
                            "score_mean_abs_error": float(np.mean(errors)) if errors else None,
                            "label_accuracy": correct/count if count else None,
                            "target": "rule reproduction only; generated labels are not independent evidence"}
    return results


def _macro_f1(expected: list[str], predicted: list[str]) -> float | None:
    labels = sorted(set(expected) | set(predicted))
    if not labels:
        return None
    values = []
    for label in labels:
        tp = sum(a == label and b == label for a,b in zip(expected,predicted))
        fp = sum(a != label and b == label for a,b in zip(expected,predicted))
        fn = sum(a == label and b != label for a,b in zip(expected,predicted))
        denom = 2*tp+fp+fn
        values.append((2*tp/denom) if denom else 0.0)
    return float(np.mean(values))


def evaluate_hk(db: MarineDB, sample_limit: int = 25000) -> dict[str, Any]:
    # Only water columns are exposed by replay_rows; sediment metals/COD never enter this path.
    with db.connect() as con:
        rows = pd.read_sql_query("""SELECT station_code,obs_date,depth,unionised_ammonia AS nh3,
            temperature AS temp_water,suspended_solids AS tss,secchi_depth_m*100 AS transparency,
            salinity,ph,orthophosphate_p AS phosphate,faecal_coliforms AS coliform,
            dissolved_oxygen AS do,bod5,evaluation_label FROM hk_observations
            WHERE evaluation_label IS NOT NULL ORDER BY station_code,obs_date,id""", con)
    if len(rows) > sample_limit:
        rows = rows.sample(n=sample_limit, random_state=42).reset_index(drop=True)
    result = {}
    for species in ("oyster", "cobia"):
        criteria = db.criteria(species)
        known = {c["code"] for c in criteria}
        expected, predicted, coverages = [], [], []
        for _, row in rows.iterrows():
            label = class_from_label(row.get("evaluation_label"))
            if label is None:
                continue
            observed = {}
            for code in known:
                raw = row.get(code)
                if raw is not None and pd.notna(raw):
                    observed[code] = {"value": float(raw), "source_tag": "lab_latest"}
            assessment = assess_rules(observed, criteria, db.scoring_config())
            if assessment["rule_label"]:
                expected.append(label)
                predicted.append(assessment["rule_label"])
                coverages.append(assessment["coverage"])
        confusion = {actual: {guess: 0 for guess in ("very_suitable", "suitable", "very_unsuitable")}
                     for actual in ("very_suitable", "suitable", "very_unsuitable")}
        for actual, guess in zip(expected, predicted):
            confusion[actual][guess] += 1
        high_total = sum(actual == "very_unsuitable" for actual in expected)
        high_recall = (sum(actual == "very_unsuitable" and guess == "very_unsuitable"
                           for actual, guess in zip(expected, predicted)) / high_total) if high_total else None
        result[species] = {"rows": len(expected),
                           "accuracy": (sum(a == b for a,b in zip(expected,predicted))/len(expected)) if expected else None,
                           "macro_f1": _macro_f1(expected, predicted), "danger_recall": high_recall,
                           "confusion_matrix": confusion,
                           "coverage_mean": float(np.mean(coverages)) if coverages else 0.0,
                           "note": "Independent HK label comparison; HK Final_Score has a different derivation and sediment fields are excluded."}
    return result


def evaluate_temporal_baseline(db: MarineDB) -> dict[str, Any]:
    with db.connect() as con:
        frame = pd.read_sql_query("""SELECT station_code,depth,obs_date,dissolved_oxygen AS do,
          temperature AS temp_water,ph,salinity,suspended_solids AS tss
          FROM hk_observations ORDER BY station_code,depth,obs_date,id""", con)
    result: dict[str, Any] = {"status": "baseline only", "horizon_label": "mẫu kế tiếp",
        "hourly_daily_model": "not trained: vandon_daily.csv and IoT history are not present",
        "per_variable": {}}
    gaps_days = []
    for _, group in frame.groupby(["station_code", "depth"], dropna=False, sort=False):
        dates = pd.to_datetime(group["obs_date"], errors="coerce").dropna().drop_duplicates().sort_values()
        gaps_days.extend(dates.diff().dt.total_seconds().dropna().div(86400).loc[lambda x: x > 0].tolist())
    result["median_observation_gap_days"] = float(median(gaps_days)) if gaps_days else None
    for code in ("do", "temp_water", "ph", "salinity", "tss"):
        actual, predicted = [], []
        for _, group in frame.groupby(["station_code", "depth"], dropna=False, sort=False):
            series = pd.to_numeric(group[code], errors="coerce").dropna().to_numpy()
            if len(series) < 5:
                continue
            cut = max(2, int(len(series)*.8))
            actual.extend(series[cut:].tolist())
            predicted.extend(series[cut-1:-1].tolist())
        mae = float(np.mean(np.abs(np.asarray(actual)-np.asarray(predicted)))) if actual else None
        result["per_variable"][code] = {"persistence_mae_next_sample": mae, "validation_rows": len(actual)}
    return result


def build_report(data_dir: Path | None = None, db_path: Path | None = None) -> dict[str, Any]:
    data_dir = data_dir or default_data_dir()
    db = MarineDB(db_path)
    prior_codes = {r["param_code"] for r in db.all("SELECT DISTINCT param_code FROM station_climatology")}
    criterion_codes = sorted({c["code"] for species in ("oyster", "cobia") for c in db.criteria(species)})
    completion_status = {code: {"source": "station_prior available" if code in prior_codes else "missing unless supplied by sensor/lab",
                                "validated_regression": False,
                                "reporting": "per-target holdout metric unavailable: no trained validated target model"}
                         for code in criterion_codes}
    return {"data_source": "project data directory; marine DSS seed database",
            "rule_reconstruction": evaluate_augmented(db, data_dir),
            "hk_independent_check": evaluate_hk(db),
            "forecast_baseline": evaluate_temporal_baseline(db),
            "completion_note": "No validated per-target GroupKFold model is shipped; unvalidated criteria remain missing or use station_prior.",
            "completion_by_parameter": completion_status,
            "known_absent_data": ["data/vandon_daily.csv", "Vân Đồn quarterly lab series", "minute IoT history"]}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    report_dir = root / "reports"
    report_dir.mkdir(exist_ok=True)
    report = build_report()
    output = report_dir / "metrics.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evaluation report written to {output.relative_to(root)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

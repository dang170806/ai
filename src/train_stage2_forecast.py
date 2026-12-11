"""Train species risk models and a lightweight multi-horizon forecaster."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .preprocessing import (CANONICAL, canonicalize, label_column, model_features,
                            monitoring_frames, normalize_name, read_csv, species_files)


def _train_forecaster(data_dir: Path, model_dir: Path, report: dict) -> None:
    frame = monitoring_frames(data_dir)
    cols = [c for c in CANONICAL if c in frame and frame[c].notna().sum() > 100]
    if not cols:
        report["forecast"] = {"status": "skipped", "reason": "No mapped numeric observations"}
        return
    rows, labels = [], []
    sequences = []
    for filename in ("EEA_coastal_water_quality_v3.csv", "HK-dataset-final.csv"):
        path = data_dir / filename
        if not path.exists():
            continue
        raw = read_csv(path)
        date_col = next((c for c in raw if normalize_name(c) in {"date", "dates", "sample date", "datetime", "timestamp"}), None)
        group_cols = [c for c in raw if normalize_name(c) in {"site", "station", "water control zone"}]
        env = canonicalize(raw).reindex(columns=cols).copy()
        if date_col:
            env["__time"] = pd.to_datetime(raw[date_col], errors="coerce", format="mixed")
            env = env.loc[env["__time"].notna()].sort_values("__time")
        if group_cols and len(env):
            env = env.join(raw[group_cols].astype(str))
            groups = [g for _, g in env.groupby(group_cols, dropna=False, sort=False)]
        else:
            groups = [env]
        sequences.extend(g[[c for c in cols if c in g]].copy() for g in groups if len(g) >= 11)
    # Some public monitoring exports have only short per-station histories. In that case
    # retain an ordered full-dataset fallback while keeping the source files separate.
    if not sequences:
        sequences = [frame[cols]]
    for seq_frame in sequences:
        seq = seq_frame[cols].ffill().bfill()
        for col in cols:
            values = seq[col].to_numpy(dtype=float)
            for i in range(6, len(values) - 4):
                history = values[i-6:i]
                future = np.asarray([values[i+1], values[i+2], values[i+4]])
                if not np.isfinite(history).all() or not np.isfinite(future).all():
                    continue
                rows.append([*history[-3:], float(np.mean(history[-3:])), float(np.std(history[-3:])),
                             float(history[-1] - history[-2]), cols.index(col)])
                labels.append(future)
    if len(rows) > 40000:
        rng = np.random.default_rng(42)
        take = rng.choice(len(rows), 40000, replace=False)
        rows, labels = np.asarray(rows)[take], np.asarray(labels)[take]
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=2.0))
    if len(rows) >= 100:
        X_train, X_valid, y_train, y_valid = train_test_split(rows, labels, test_size=.2, random_state=42)
        model.fit(X_train, y_train)
        forecast_valid = model.predict(X_valid)
        persistence = np.repeat(np.asarray(X_valid)[:, 2:3], 3, axis=1)
        ridge_rmse = float(np.sqrt(mean_squared_error(y_valid, forecast_valid)))
        persistence_rmse = float(np.sqrt(mean_squared_error(y_valid, persistence)))
        joblib.dump({"model": model, "columns": cols, "feature_count": 7,
                     "horizons": [6, 12, 24], "model_name": "Ridge multi-horizon"},
                    model_dir / "stage2_forecaster.joblib")
        report["forecast"] = {"status": "trained", "model": "Ridge multi-horizon",
                              "features": cols, "training_windows": len(rows), "horizons_hours": [6, 12, 24],
                              "validation_rows": len(X_valid), "ridge_rmse": ridge_rmse,
                              "persistence_rmse": persistence_rmse}
    else:
        report["forecast"] = {"status": "skipped", "reason": "Too few sequence windows"}


def _train_species(data_dir: Path, model_dir: Path, report: dict, species: str,
                   use_100k: bool) -> None:
    train_path, test_path = species_files(data_dir, species, use_100k)
    train, test = read_csv(train_path), read_csv(test_path)
    target = label_column(train)
    if target not in test:
        raise ValueError(f"Test file is missing label column {target}")
    features = model_features(train, target)
    features = [c for c in features if c in test]
    train, test = train.dropna(subset=[target]), test.dropna(subset=[target])
    # The generated score is derived from the same rule as label3 and would leak the answer.
    features = [c for c in features if "score" not in c.lower()]
    X_train, X_test = train[features], test[features]
    y_train, y_test = train[target].astype(str), test[target].astype(str)
    clf = make_pipeline(SimpleImputer(strategy="median"),
                        RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                                               class_weight="balanced_subsample", n_jobs=-1,
                                               random_state=42, max_features="sqrt"))
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    labels = sorted(set(y_train) | set(y_test))
    report[f"risk_{species}"] = {
        "model": "RandomForestClassifier", "train_rows": int(len(train)), "test_rows": int(len(test)),
        "features": features, "label_column": target, "classes": labels,
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "danger_recall": float(recall_score(y_test, pred, labels=[max(labels, key=lambda s: _severity(s))],
                                               average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    joblib.dump({"model": clf, "features": features, "label_column": target,
                 "classes": labels, "model_name": "RandomForestClassifier"},
                model_dir / f"stage2_risk_{species}.joblib")


def _severity(label: str) -> int:
    low = label.lower()
    if any(x in low for x in ("không nuôi", "rất không", "nguy hiểm", "danger")): return 3
    if "không phù hợp" in low: return 2
    if any(x in low for x in ("tạm", "cảnh báo", "warning")): return 2
    if "phù hợp" in low or "safe" in low: return 0
    return 1


def train_stage2(data_dir: Path, model_dir: Path, report: dict, use_100k: bool = False) -> None:
    _train_forecaster(data_dir, model_dir, report)
    for species in ("cagio", "hau"):
        _train_species(data_dir, model_dir, report, species, use_100k)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--use-100k", action="store_true")
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    train_stage2(args.data_dir, args.model_dir, report, args.use_100k)
    (args.model_dir / "metrics_report.json").write_text(__import__("json").dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

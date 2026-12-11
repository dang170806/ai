"""Train and benchmark the virtual-sensing imputation model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from packaging.version import Version

if Version(sklearn.__version__) < Version("1.10"):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from .preprocessing import CANONICAL, monitoring_frames


def fit_stage1(data_dir: Path, model_dir: Path, report: dict) -> None:
    frame = monitoring_frames(data_dir)
    cols = [c for c in CANONICAL if c in frame and frame[c].notna().sum() >= 50]
    if len(cols) < 2:
        raise ValueError("Monitoring CSVs expose fewer than two usable canonical fields")
    x = frame[cols].replace([np.inf, -np.inf], np.nan)
    x = x.loc[:, x.notna().mean() >= 0.02]
    cols = list(x.columns)
    if len(x) > 30000:
        x = x.sample(30000, random_state=42)
    # Validation masks observed values to measure reconstruction, without target leakage.
    complete = x.dropna(thresh=max(2, int(len(cols) * .6)))
    if len(complete) < 50:
        complete = x.fillna(x.median(numeric_only=True))
    train, valid = train_test_split(complete, test_size=.2, random_state=42)
    rng = np.random.default_rng(42)
    mask = rng.random(valid.shape) < .2
    truth = valid.to_numpy(dtype=float, copy=True)
    masked_values = truth.copy()
    masked_values[mask] = np.nan
    masked = pd.DataFrame(masked_values, columns=cols, index=valid.index)
    try:
        from lightgbm import LGBMRegressor
        estimator = LGBMRegressor(n_estimators=80, max_depth=8, learning_rate=.06,
                                  verbosity=-1, n_jobs=-1, random_state=42)
        model_name = "IterativeImputer+LightGBM"
    except ImportError:
        estimator = ExtraTreesRegressor(n_estimators=25, max_depth=12, min_samples_leaf=2,
                                        n_jobs=-1, random_state=42)
        model_name = "IterativeImputer+ExtraTrees (LightGBM unavailable)"
    imputer = IterativeImputer(estimator=estimator, max_iter=5, tol=1e-2,
                               initial_strategy="median", random_state=42,
                               skip_complete=True)
    # Scaler is persisted and used consistently at inference; tree estimator is scale invariant.
    scaler = RobustScaler().fit(train)
    scaled = pd.DataFrame(scaler.transform(train), columns=cols, index=train.index)
    imputer.fit(scaled)
    pred = imputer.transform(pd.DataFrame(scaler.transform(masked), columns=cols))
    predicted = scaler.inverse_transform(pred)
    score_mask = mask & np.isfinite(truth)
    metrics = {"mae": float(mean_absolute_error(truth[score_mask], predicted[score_mask])) if score_mask.any() else None,
               "rmse": float(np.sqrt(mean_squared_error(truth[score_mask], predicted[score_mask]))) if score_mask.any() else None,
               "r2": float(r2_score(truth[score_mask], predicted[score_mask])) if score_mask.sum() > 2 else None}
    mean_baseline = SimpleImputer(strategy="mean").fit(train)
    mean_pred = mean_baseline.transform(masked)
    mean_metrics = {"mae": float(mean_absolute_error(truth[score_mask], mean_pred[score_mask])) if score_mask.any() else None,
                    "rmse": float(np.sqrt(mean_squared_error(truth[score_mask], mean_pred[score_mask]))) if score_mask.any() else None,
                    "r2": float(r2_score(truth[score_mask], mean_pred[score_mask])) if score_mask.sum() > 2 else None}
    baseline = KNNImputer(n_neighbors=5, weights="distance").fit(train)
    base_pred = baseline.transform(masked)
    base_metrics = {"mae": float(mean_absolute_error(truth[score_mask], base_pred[score_mask])) if score_mask.any() else None,
                    "rmse": float(np.sqrt(mean_squared_error(truth[score_mask], base_pred[score_mask]))) if score_mask.any() else None,
                    "r2": float(r2_score(truth[score_mask], base_pred[score_mask])) if score_mask.sum() > 2 else None}
    residuals = np.abs(truth[score_mask] - predicted[score_mask]) if score_mask.any() else np.zeros((0, len(cols)))
    mae_by_col = {}
    residual_std_by_col = {}
    for i, col in enumerate(cols):
        idx = score_mask[:, i]
        mae_by_col[col] = float(np.mean(np.abs(truth[idx, i] - predicted[idx, i]))) if idx.any() else 0.0
        residual_std_by_col[col] = float(np.std(truth[idx, i] - predicted[idx, i])) if idx.any() else 0.0
    joblib.dump({"columns": cols, "scaler": scaler, "imputer": imputer,
                 "mae_by_column": mae_by_col, "residual_std_by_column": residual_std_by_col,
                 "model_name": model_name},
                model_dir / "stage1_imputer.joblib")
    report["stage1"] = {"model_name": model_name, "model": metrics,
                        "baseline_mean": mean_metrics, "baseline_knn": base_metrics,
                        "columns": cols, "mae_by_column": mae_by_col,
                        "residual_std_by_column": residual_std_by_col,
                        "validation_rows": int(len(valid)), "masked_fraction": .2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    fit_stage1(args.data_dir, args.model_dir, report)
    (args.model_dir / "metrics_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

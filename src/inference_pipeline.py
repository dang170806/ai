"""Production inference facade for imputation, forecasting, risk and explanations."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .preprocessing import (CANONICAL, canonical_column, canonicalize, label_column,
                            model_features, read_csv, species_files)
from .recommendations import explain


class AquaculturePredictor:
    def __init__(self, model_dir: Path | str | None = None, data_dir: Path | str | None = None):
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parents[1] / "models"
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parents[2]
        self.stage1 = self._load("stage1_imputer.joblib", required=False)
        self.forecaster = self._load("stage2_forecaster.joblib", required=False)
        self.risk = {s: self._load(f"stage2_risk_{s}.joblib", required=False) for s in ("cagio", "hau")}
        self.templates = {s: self._template(s) for s in ("cagio", "hau")}

    def _load(self, filename: str, required: bool = True):
        path = self.model_dir / filename
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Model artifact missing: {path}. Run python train_all.py first.")
            return None
        return joblib.load(path)

    def _template(self, species: str) -> dict[str, float]:
        try:
            train, _ = species_files(self.data_dir, species)
            frame = read_csv(train)
            target = label_column(frame)
            features = model_features(frame, target)
            return {c: float(pd.to_numeric(frame[c], errors="coerce").median()) for c in features}
        except Exception:
            return {}

    @staticmethod
    def _species(species: str) -> str:
        s = species.lower()
        return "hau" if s in {"hau", "oyster", "hàu"} else "cagio"

    def _impute(self, values: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
        canonical = {}
        for name, value in values.items():
            key = canonical_column(str(name))
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if key and np.isfinite(number):
                canonical[key] = number
        if not self.stage1:
            return canonical, {}
        cols = self.stage1["columns"]
        row = pd.DataFrame([{c: canonical.get(c, np.nan) for c in cols}], columns=cols)
        scaled = self.stage1["scaler"].transform(row)
        result = self.stage1["scaler"].inverse_transform(self.stage1["imputer"].transform(scaled))[0]
        imputed = {c: float(v) for c, v in zip(cols, result) if c not in canonical}
        return {**imputed, **canonical}, imputed

    def predict(self, values: dict[str, Any], species: str = "cagio", history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        key = self._species(species)
        full_canonical, imputed = self._impute(values)
        actual_input = {}
        for name, value in values.items():
            try:
                num = float(value)
                if np.isfinite(num): actual_input[str(name)] = num
            except (ValueError, TypeError):
                pass
        full_values = dict(self.templates.get(key, {}))
        full_values.update(actual_input)
        # Transfer recognized Stage 1 features into the species-specific column vocabulary.
        feature_columns = (self.risk[key] or {}).get("features", [])
        for col in feature_columns:
            canonical_name = canonical_column(col)
            if canonical_name in full_canonical:
                full_values[col] = full_canonical[canonical_name]
        result: dict[str, Any] = {"species": key, "observed": actual_input,
                                  "imputed": imputed, "completed": full_canonical}
        model_bundle = self.risk[key]
        if model_bundle:
            model = model_bundle["model"]
            X = pd.DataFrame([{c: full_values.get(c, np.nan) for c in model_bundle["features"]}])
            result["risk_label"] = str(model.predict(X)[0])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                result["risk_probabilities"] = {str(c): float(p) for c, p in zip(model.classes_, probs)}
            result["model_features"] = model_bundle["features"]
        else:
            result["risk_label"] = "Chưa huấn luyện mô hình rủi ro"
            result["risk_probabilities"] = {}
        result["explanations"] = explain(full_canonical)
        result["forecast"] = self._forecast(full_canonical, history)
        return result

    def _forecast(self, current: dict[str, float], history: list[dict[str, Any]] | None) -> dict[str, dict[str, float]]:
        if not self.forecaster:
            return {}
        cols = self.forecaster["columns"]
        result = {}
        hist = history or []
        for name in cols:
            past = []
            for sample in hist[-6:]:
                mapped = canonicalize(pd.DataFrame([sample]))
                past.append(float(mapped.iloc[0][name]) if name in mapped and pd.notna(mapped.iloc[0][name]) else np.nan)
            value = current.get(name)
            past.append(float(value) if value is not None else np.nan)
            finite = [v for v in past if np.isfinite(v)]
            if not finite: continue
            series = ([finite[0]] * 6 + finite)[-6:]
            row = [[*series[-3:], float(np.mean(series[-3:])), float(np.std(series[-3:])),
                    float(series[-1] - series[-2]), cols.index(name)]]
            prediction = self.forecaster["model"].predict(row)[0]
            result[name] = {f"+{h}h": float(v) for h, v in zip((6, 12, 24), prediction)}
        return result

    def predict_frame(self, frame: pd.DataFrame, species: str = "cagio") -> pd.DataFrame:
        rows = []
        records = frame.to_dict(orient="records")
        history: list[dict[str, Any]] = []
        for record in records:
            output = self.predict(record, species, history[-6:])
            merged = dict(record)
            merged["risk_label"] = output["risk_label"]
            for name, value in output["completed"].items(): merged[f"completed_{name}"] = value
            rows.append(merged)
            history.append(record)
        return pd.DataFrame(rows)

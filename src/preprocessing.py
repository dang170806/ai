"""CSV loading, robust schema mapping, and environmental feature preparation."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_ALIASES = {
    "temperature": ["temperature", "temp", "nhiet do nuoc bien", "temperature c"],
    "salinity": ["salinity", "sal", "do man"],
    "ph": ["ph"],
    "do": ["do", "dissolved oxygen", "oxy hoa tan"],
    "turbidity": ["turbidity", "do duc", "transparency", "secchi disc depth m"],
    "tss": ["tss", "suspended solids", "tong chat ran lo lung"],
    "ammonia": ["nh3", "nh4", "unionised ammonia", "amoni"],
    "phosphate": ["po4", "orthophosphate phosphorus", "phosphat"],
    "nitrate": ["no3", "nitrate"],
    "bod": ["bod", "bod5", "biochemical oxygen demand"],
    "cod": ["cod", "chemical oxygen demand"],
    "chlorophyll_a": ["chl a", "chl_a", "chlorophyll"],
    "cyanide": ["cyanide", "cn", "xianua"],
    "coliform": ["coliform"],
    "alkalinity": ["alkalinity", "do kiem"],
    "h2s": ["h2s"],
}
CANONICAL = list(CANONICAL_ALIASES)
SENSOR_FEATURES = ["temperature", "salinity", "ph", "do", "turbidity"]
NON_FEATURE_TOKENS = ("score", "label", "evaluation", "class", "risk")


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def canonical_column(name: str) -> str | None:
    norm = normalize_name(name)
    for key, aliases in CANONICAL_ALIASES.items():
        if any(normalize_name(alias) == norm or
               (len(normalize_name(alias)) > 3 and normalize_name(alias) in norm)
               for alias in aliases):
            return key
    return None


def read_csv(path: Path) -> pd.DataFrame:
    errors = []
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeError as exc:
            errors.append(str(exc))
    raise ValueError(f"Unable to decode {path}: {'; '.join(errors)}")


def canonicalize(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for col in frame.columns:
        key = canonical_column(str(col))
        if key and key not in out:
            out[key] = pd.to_numeric(frame[col], errors="coerce")
    return out


def monitoring_frames(data_dir: Path) -> pd.DataFrame:
    parts = []
    for name in ("EEA_coastal_water_quality_v3.csv", "HK-dataset-final.csv"):
        path = data_dir / name
        if path.exists():
            part = canonicalize(read_csv(path))
            if not part.empty:
                parts.append(part)
    if not parts:
        raise FileNotFoundError(f"No EEA/HK monitoring CSVs found in {data_dir}")
    combined = pd.concat(parts, ignore_index=True, sort=False)
    return combined.replace([np.inf, -np.inf], np.nan)


def numeric_environment(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in frame.columns if not any(t in normalize_name(c) for t in NON_FEATURE_TOKENS)]
    result = frame[columns].apply(pd.to_numeric, errors="coerce")
    result = result.replace([np.inf, -np.inf], np.nan)
    return result.dropna(axis=1, how="all")


def species_files(data_dir: Path, species: str, use_100k: bool = False) -> tuple[Path, Path]:
    folder = "cá giò" if species == "cagio" else "hàu"
    size = "100k" if use_100k else "50k"
    base = data_dir / folder / f"data_aug_full_rule_{size}"
    train, test = base.with_name(base.name + "_train.csv"), base.with_name(base.name + "_test.csv")
    if not train.exists() or not test.exists():
        raise FileNotFoundError(f"Expected train/test CSVs for {species}: {train}, {test}")
    return train, test


def label_column(frame: pd.DataFrame) -> str:
    for col in frame.columns:
        if normalize_name(col) in {"label3", "evaluation label", "risk", "risk label", "label"}:
            return col
    candidates = [c for c in frame if any(t in normalize_name(c) for t in NON_FEATURE_TOKENS)]
    if candidates:
        return candidates[0]
    raise ValueError("No risk/label column detected in species data")


def model_features(frame: pd.DataFrame, target: str) -> list[str]:
    features = [c for c in frame.select_dtypes(include=[np.number]).columns
                if c != target and not any(t in normalize_name(c) for t in NON_FEATURE_TOKENS)]
    if not features:
        raise ValueError("No numeric environmental features found")
    return features

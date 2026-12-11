"""Exact, accent-safe CSV/header mapping loaded from config/columns.yaml."""
from __future__ import annotations

import re
import json
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def normalize_name(value: str) -> str:
    value = str(value).replace("Đ", "D").replace("đ", "d").casefold()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def column_map(path: Path | None = None) -> dict[str, str]:
    path = path or ROOT / "config" / "columns.yaml"
    # JSON is a strict subset of YAML, so these config files stay dependency-free.
    config = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for code, aliases in config["columns"].items():
        mapping[normalize_name(code)] = code
        for alias in aliases:
            key = normalize_name(alias)
            if key in mapping and mapping[key] != code:
                raise ValueError(f"Ambiguous column alias {alias!r}: {mapping[key]} vs {code}")
            mapping[key] = code
    return mapping


def resolve_column(name: str, mapping: dict[str, str] | None = None) -> str | None:
    return (mapping or column_map()).get(normalize_name(name))

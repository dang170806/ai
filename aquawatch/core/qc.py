"""Physical-range, saturation, flatline and robust-spike input quality checks."""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any

from .columns import ROOT


def check_values(values: dict[str, Any], history: list[dict[str, Any]] | None = None) -> dict[str, list[str]]:
    cfg = json.loads((ROOT / "config" / "units.yaml").read_text(encoding="utf-8"))
    ranges, saturation = cfg["physical_ranges"], cfg["saturation"]
    flags: dict[str, list[str]] = {}
    for code, raw in values.items():
        if raw is None or raw == "":
            flags.setdefault(code, []).append("missing")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            flags.setdefault(code, []).append("invalid_numeric")
            continue
        if code in ranges:
            lo, hi = ranges[code]
            if value < lo or value > hi:
                flags.setdefault(code, []).append("out_of_range")
        elif code in cfg["nonnegative"] and value < 0:
            flags.setdefault(code, []).append("out_of_range")
        if code in saturation and value == float(saturation[code]):
            flags.setdefault(code, []).append("saturated")
        series = []
        for row in (history or [])[-30:]:
            try:
                v = float(row.get(code))
                if v == v:
                    series.append(v)
            except (TypeError, ValueError):
                continue
        if len(series) >= 30 and all(v == value for v in series[-30:]):
            flags.setdefault(code, []).append("flatline")
        if len(series) >= 8:
            median = sorted(series)[len(series)//2]
            deviations = sorted(abs(v - median) for v in series)
            mad = deviations[len(deviations)//2]
            if mad > 0 and abs(value - median) > 6 * mad:
                flags.setdefault(code, []).append("spike")
    return flags

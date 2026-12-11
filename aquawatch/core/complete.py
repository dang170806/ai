"""Complete a species criterion vector while preserving honest value provenance."""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from .db import MarineDB


def nh3_from_total_nh4(nh4_total: float, ph: float, temp_c: float, salinity: float) -> float:
    """Salinity-corrected un-ionized fraction (Florida DEP SOP / Emerson relation).

    The correction term uses ionic strength, not salinity directly. Valid only for
    the SOP's stated bounds; outside those bounds the caller must use another source.
    """
    if not (5 <= salinity <= 35 and 5 <= temp_c <= 35 and 7.8 <= ph <= 8.3):
        raise ValueError("NH3 equilibrium estimate outside validated salinity/temperature/pH range")
    ionic_strength = 19.9273 * salinity / (1000.0 - 1.005109 * salinity)
    pka = 0.0901821 + 2729.92 / (temp_c + 273.2) + (0.1552 - 0.0003142 * temp_c) * ionic_strength
    fraction = 1.0 / (1.0 + 10.0 ** (pka - ph))
    return nh4_total * fraction


def complete_values(db: MarineDB, species: str, profile_code: str,
                    observed: dict[str, float], station_code: str | None = None,
                    when: datetime | None = None,
                    qc_flags: dict[str, list[str]] | None = None) -> dict[str, dict[str, Any]]:
    profile = db.profile(profile_code)
    allowed = {row["param_code"] for row in profile["params"]}
    qc_flags = qc_flags or {}
    moment = when or datetime.now()
    available: dict[str, dict[str, Any]] = {}

    for code, raw in observed.items():
        if code not in allowed:
            continue
        flags = qc_flags.get(code, [])
        if flags and any(f in flags for f in ("out_of_range", "saturated", "invalid_numeric")):
            continue
        available[code] = {"value": float(raw), "source_tag": "sensor", "confidence": "high",
                           "ci_low": None, "ci_high": None, "qc_flags": flags}

    # Historic priors only come from DB's water-only climatology, never sediment columns.
    for criterion in db.criteria(species):
        code = criterion["code"]
        if code in available:
            continue
        prior = db.prior(station_code, moment.month, code)
        if prior:
            available[code] = {"value": prior["median_value"], "source_tag": "station_prior",
                               "confidence": "low", "ci_low": prior["p10"], "ci_high": prior["p90"],
                               "n": prior["n"], "note": f"Climatology station {station_code}, month {moment.month}"}

    # The DB defines oyster's criterion as free NH3; compute it only with all 4 inputs.
    if species == "oyster" and ("nh3" not in available or available["nh3"].get("source_tag") == "station_prior"):
        requirements = ("nh4", "ph", "temp_water", "salinity")
        if all(code in available for code in requirements):
            source_tags = {available[c]["source_tag"] for c in requirements}
            level = "physics" if source_tags <= {"sensor", "station_prior"} else "missing"
            if level == "physics":
                try:
                    estimate = nh3_from_total_nh4(*(float(available[c]["value"]) for c in requirements))
                except ValueError:
                    estimate = None
                if estimate is not None:
                    confidence = "low" if "station_prior" in source_tags else "medium"
                    available["nh3"] = {"value": estimate, "source_tag": "physics", "confidence": confidence,
                                        "ci_low": None, "ci_high": None,
                                        "note": "Salinity-corrected equilibrium estimate; validate NH4 reporting basis",
                                        "depends_on": list(requirements)}

    result = {}
    for criterion in db.criteria(species):
        code = criterion["code"]
        result[code] = available.get(code, {"value": None, "source_tag": "missing",
                                            "confidence": None, "ci_low": None, "ci_high": None,
                                            "note": "No sensor value, validated estimate, or station prior available"})
    return result

"""End-to-end per-species DSS: QC -> completion -> expert rules -> overrides."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .complete import complete_values
from .db import MarineDB
from .explain import recommendations
from .qc import check_values
from .rules import assess_rules


def assess_one(db: MarineDB, species: str, profile: str, observed: dict[str, float],
               station_code: str | None = None, when: datetime | None = None,
               history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    flags = check_values(observed, history)
    rejected = {code: items for code, items in flags.items()
                if any(f in items for f in ("out_of_range", "saturated", "invalid_numeric"))}
    if rejected:
        return {"species": species, "profile": profile, "station_code": station_code,
                "observed": observed, "qc_flags": flags, "sensor_fault": True,
                "rejected_values": rejected, "values": {}, "rule_score": None,
                "rule_label": None, "final_level": "gray", "coverage": 0.0,
                "top_factors": [], "overrides_applied": [], "ml_label": None,
                "coverage_warning": True}
    completed = complete_values(db, species, profile, observed, station_code, when, flags)
    criteria = db.criteria(species)
    score = assess_rules(completed, criteria, db.scoring_config())
    return {"species": species, "profile": profile, "station_code": station_code,
            "observed": observed, "qc_flags": flags, "values": completed,
            **score, "top_factors": recommendations(score["top_factors"]),
            "ml_label": None, "ml_probs": None,
            "coverage_warning": score["coverage"] < 0.6}

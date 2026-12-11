"""Expert scoring rules loaded from marine_dss.db; no fuzzy threshold matching."""
from __future__ import annotations

from typing import Any

from .db import MarineDB


def level_for(value: float, ranges: list[dict[str, Any]]) -> tuple[str, float]:
    # The DB's expert definition checks very_suitable, then suitable; otherwise unsuitable.
    for wanted in ("very_suitable", "suitable"):
        for row in ranges:
            if row["level"] != wanted:
                continue
            lo, hi = row["min_value"], row["max_value"]
            above = lo is None or (value >= lo if row["min_inclusive"] else value > lo)
            below = hi is None or (value <= hi if row["max_inclusive"] else value < hi)
            if above and below:
                return wanted, float(row["weight"])
    return "very_unsuitable", 0.0


def label_for_score(score: float | None) -> str | None:
    if score is None:
        return None
    if score < 0.60:
        return "very_unsuitable"
    if score <= 0.85:
        return "suitable"
    return "very_suitable"


def assess_rules(values: dict[str, dict[str, Any]], criteria: list[dict[str, Any]],
                 config: dict[str, str] | None = None) -> dict[str, Any]:
    config = config or {}
    n = len(criteria)
    denom_all = sum(n - c["rank"] + 1 for c in criteria)
    numerator = denom_available = 0.0
    factors = []
    missing = 0
    for criterion in criteria:
        code = criterion["code"]
        record = values.get(code, {"value": None, "source_tag": "missing"})
        value = record.get("value")
        if value is None or record.get("source_tag") == "missing":
            missing += 1
            continue
        level, weight = level_for(float(value), criterion["ranges"])
        rank_weight = n - criterion["rank"] + 1
        numerator += rank_weight * weight
        denom_available += rank_weight
        if level != "very_suitable":
            violated = next((r for r in criterion["ranges"] if r["level"] == level), None)
            factors.append({"code": code, "name_vi": criterion["name_vi"], "value": float(value),
                            "unit": criterion["unit"], "level": level, "rank": criterion["rank"],
                            "weight": rank_weight * (1.0 - weight), "source_tag": record.get("source_tag"),
                            "ci_low": record.get("ci_low"), "ci_high": record.get("ci_high"),
                            "range": violated})
    score = numerator / denom_available if denom_available else None
    base_label = label_for_score(score)
    red_rank = int(config.get("override_red_top_rank", 5))
    yellow_rank = int(config.get("override_yellow_top_rank", 10))
    red = sorted([f for f in factors if f["level"] == "very_unsuitable" and f["rank"] <= red_rank], key=lambda x: x["rank"])
    yellow = sorted([f for f in factors if f["level"] == "very_unsuitable" and f["rank"] <= yellow_rank], key=lambda x: x["rank"])
    overrides = []
    if red:
        final = "red"
        overrides.append({"level": "red", "code": red[0]["code"], "reason": "very_unsuitable criterion in top five ranks"})
    elif yellow:
        final = "yellow"
        overrides.append({"level": "yellow", "code": yellow[0]["code"], "reason": "very_unsuitable criterion in top ten ranks"})
    elif base_label == "very_unsuitable":
        final = "red"
    elif base_label == "suitable":
        final = "yellow"
    elif base_label == "very_suitable":
        final = "green"
    else:
        final = "gray"
    factors.sort(key=lambda x: (-x["weight"], x["rank"]))
    coverage = denom_available / denom_all if denom_all else 0.0
    return {"rule_score": score, "rule_label": base_label, "final_level": final,
            "coverage": coverage, "criteria_count": n, "available_count": n-missing,
            "missing_count": missing, "top_factors": factors[:3], "overrides_applied": overrides}

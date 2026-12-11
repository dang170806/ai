"""Honest per-sensor persistence and timestamp-aware next-observation forecast."""
from __future__ import annotations

from datetime import datetime
from statistics import median
from typing import Any

import numpy as np


def forecast_next(history: list[dict[str, Any]], sensor_codes: list[str],
                  time_key: str = "ts") -> dict[str, Any]:
    if len(history) < 2:
        return {"status": "unavailable", "reason": "Cần ít nhất hai bản ghi có thứ tự thời gian.",
                "horizon_label": "mẫu kế tiếp", "variables": []}
    times = []
    for row in history:
        try:
            times.append(datetime.fromisoformat(str(row[time_key])[:19]))
        except (KeyError, ValueError, TypeError):
            continue
    gaps = [(b-a).total_seconds() for a,b in zip(times, times[1:]) if (b-a).total_seconds() > 0]
    gap_seconds = median(gaps) if gaps else None
    variables = []
    for code in sensor_codes:
        vals = []
        for row in history:
            try:
                value = float(row.get(code))
                if np.isfinite(value): vals.append(value)
            except (TypeError, ValueError):
                pass
        if not vals:
            continue
        variables.append({"code": code, "value": vals[-1], "method": "persistence",
                          "ci_low": float(np.quantile(vals, .1)), "ci_high": float(np.quantile(vals, .9)),
                          "interval_kind": "historical p10–p90 (not a calibrated prediction interval)"})
    if not variables:
        return {"status": "unavailable", "reason": "Không có chuỗi số hợp lệ cho sensor đang chọn.",
                "horizon_label": "mẫu kế tiếp", "variables": []}
    return {"status": "baseline_only", "reason": "Chưa có chuỗi Vân Đồn theo ngày hoặc feed IoT đủ dài để xác thực mô hình theo giờ/ngày.",
            "horizon_label": "mẫu kế tiếp", "median_gap_seconds": gap_seconds, "variables": variables}

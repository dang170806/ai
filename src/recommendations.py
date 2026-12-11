"""Species aware thresholds, explanations and actionable operating guidance."""
from __future__ import annotations

import re

THRESHOLDS = {
    "temperature": (20, 30), "salinity": (20, 36), "ph": (7.5, 8.5),
    "do": (5, 12), "turbidity": (2, 100), "tss": (0, 50),
    "ammonia": (0, 0.5), "phosphate": (0, 0.2), "bod": (0, 5), "cod": (0, 20),
}
GUIDANCE = {
    "do": "DO thấp: kiểm tra đầu dò và tăng sục khí/quạt nước; theo dõi lại sau khi vận hành.",
    "ammonia": "Amoni cao: giảm cho ăn tạm thời, kiểm tra đáy ao/lồng và xác nhận bằng phép đo độc lập.",
    "salinity": "Độ mặn lệch nhanh: kiểm tra ảnh hưởng mưa/nước ngọt và theo dõi tầng nước ổn định.",
    "ph": "pH ngoài khoảng: kiểm tra hiệu chuẩn đầu dò và theo dõi biến động ngày đêm.",
    "temperature": "Nhiệt độ ngoài khoảng: kiểm tra độ sâu/lưu thông nước và giảm tác động thao tác nuôi.",
    "tss": "TSS cao: kiểm tra nguồn nước và chất rắn lơ lửng; cân nhắc giảm khuấy đáy.",
    "bod": "BOD cao: kiểm tra tải hữu cơ, thức ăn dư và vệ sinh khu vực nuôi.",
    "cod": "COD cao: xác minh bằng mẫu phòng thí nghiệm và kiểm tra nguồn ô nhiễm hữu cơ.",
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def explain(values: dict[str, float], limit: int = 3) -> list[dict[str, str | float]]:
    deviations = []
    for name, raw in values.items():
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        k = _key(name)
        norm = next((t for t in THRESHOLDS if t in k or k == t), None)
        if not norm:
            continue
        low, high = THRESHOLDS[norm]
        distance = max(low - value, value - high, 0.0)
        if distance > 0:
            deviations.append({"feature": name, "value": value,
                               "impact": distance / max(high - low, 1e-9),
                               "recommendation": GUIDANCE.get(norm, "Kiểm tra lại phép đo và nguồn nước.")})
    return sorted(deviations, key=lambda x: float(x["impact"]), reverse=True)[:limit]


def risk_text(label: object) -> str:
    text = str(label).lower()
    if any(x in text for x in ("không nuôi", "rất không", "nguy hiểm", "high", "danger")):
        return "Nguy hiểm"
    if "không phù hợp" in text or "cảnh báo" in text or "warning" in text:
        return "Cảnh báo"
    if any(x in text for x in ("phù hợp", "safe", "an toàn")):
        return "An toàn"
    if "moderate" in text:
        return "Cảnh báo"
    return str(label)

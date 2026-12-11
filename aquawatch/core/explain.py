"""Readable explanations and recommendations keyed by DB parameter code."""
from __future__ import annotations

from typing import Any

RECOMMENDATIONS = {
    "do": "Kiểm tra đầu dò DO; tăng sục khí và xác nhận lại bằng phép đo độc lập.",
    "temp_water": "Xác nhận nhiệt độ và theo dõi biến động; giảm thao tác gây sốc cho vật nuôi.",
    "salinity": "Kiểm tra độ mặn sau mưa/trao đổi nước; theo dõi các lớp nước ổn định.",
    "ph": "Hiệu chuẩn đầu dò pH và đo lại theo chu kỳ ngày đêm.",
    "nh4": "Giảm cho ăn tạm thời; kiểm tra chất thải và xác nhận NH4 bằng phép đo phù hợp.",
    "nh3": "Xác nhận NH3/NH4, pH và nhiệt độ; giảm tải hữu cơ nếu mức cao được xác nhận.",
    "tss": "Kiểm tra chất rắn lơ lửng và hạn chế khuấy đáy khi TSS tăng.",
    "transparency": "Độ trong thấp: kiểm tra chất rắn/tảo và đối chiếu bằng đĩa Secchi.",
    "phosphate": "Đối chiếu phosphate bằng mẫu nước; kiểm tra tải dinh dưỡng đầu vào.",
    "bod5": "Kiểm tra tải hữu cơ, thức ăn dư và vệ sinh khu vực nuôi.",
    "cod": "Xác nhận COD bằng mẫu nước đã kiểm tra đơn vị; không dùng kết quả mg/kg trầm tích.",
    "coliform": "Lấy mẫu vi sinh xác nhận và kiểm tra nguồn nước cấp.",
}


def recommendations(factors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**f, "recommendation": RECOMMENDATIONS.get(f["code"],
             "Lấy mẫu xác nhận thông số này và kiểm tra nguồn gây biến động.")} for f in factors]

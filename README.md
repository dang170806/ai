# AquaWatch AI

Dashboard hỗ trợ quyết định cho nuôi hàu và cá giò. Hệ thống đọc ngưỡng chuyên gia từ `data/vibe_pack/marine_dss.db`, đánh giá trước bằng luật, áp dụng ghi đè đỏ/vàng cho tiêu chí ưu tiên cao, và ghi rõ nguồn của từng giá trị. Các giá trị không có phép đo, mô hình đã kiểm chứng, hoặc tiên nghiệm trạm sẽ giữ là **chưa có**; không lấy median của tập train để giả làm kết quả.

## Cấu trúc chính

- `aquawatch/core/`: đọc DB, ánh xạ tên cột, QC, hoàn thiện theo nguồn, chấm luật, giải thích và persistence baseline.
- `config/`: ánh xạ header chính xác, giới hạn vật lý và cấu hình cảnh báo. File `.yaml` dùng cú pháp JSON (một tập con hợp lệ của YAML) để không thêm parser runtime.
- `data/`: CSV dự án, DB SQLite đã kiểm chứng, schema và script dựng DB từ gói AquaWatch.
- `train/evaluate.py`: đánh giá tái tạo luật, đối chiếu nhãn HK và sai số persistence theo biến.
- `reports/metrics.json`: được tạo bằng lệnh đánh giá, không chứa đường dẫn máy cá nhân.
- `tests/`: kiểm thử luật, biên, nguồn, QC, ánh xạ tên và dự báo.

## Cài đặt và chạy (PowerShell)

```powershell
cd aquaculture-ai-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python train_all.py
python -m pytest -q
streamlit run app.py
```

`AQUAWATCH_DATA` có thể trỏ tới thư mục dữ liệu khác; thư mục đó cần chứa `vibe_pack/marine_dss.db` và các CSV dùng trong đánh giá.

Để dựng lại DB từ CSV HK và seed kèm theo: `python data/vibe_pack/build_db.py . data/vibe_pack/marine_dss.db`.

## Dữ liệu và giới hạn hiện tại

- Hai sensor profile lấy từ DB: `device_slide20` (COD, NH4, pH, nhiệt độ, TSS) và `vandon_daily` (DO, pH, nhiệt độ, TSS). Form và QC lấy danh sách tham số từ profile, không tự đặt một danh sách sensor khác.
- HK replay lọc theo trạm và tầng nước, chỉ đọc trường chất lượng nước. COD/kim loại mg/kg trầm tích không đi vào tiêu chí nước. Độ trong Secchi được đổi từ mét sang cm; độ đục NTU là biến riêng.
- Station prior lấy p10/median/p90 theo trạm và tháng từ climatology trong DB, gắn nhãn `station_prior`. Kết quả quý Vân Đồn chưa có nên không tự tạo `lab_latest`.
- Đánh giá loài dùng đúng 40 tiêu chí/139 khoảng ngưỡng trong DB. Tập augment chỉ dùng để kiểm tra tái tạo luật; độ chính xác đó không được xem là bằng chứng ML độc lập.
- Chưa có chuỗi Vân Đồn theo ngày hoặc feed IoT phút trong repo. Vì vậy dashboard chỉ phát lại HK theo thứ tự trạm/tầng/ngày và dùng persistence với tên **mẫu kế tiếp**; không gọi đó là +6h/+24h. Khoảng p10–p90 hiển thị là phân vị lịch sử, chưa phải prediction interval đã hiệu chuẩn.
- Chưa bật mô hình hồi quy cho các tiêu chí thiếu vì chưa có kiểm chứng GroupKFold theo trạm cho từng mục tiêu. Những tiêu chí không có sensor hay station prior sẽ là `missing`; `reports/metrics.json` ghi rõ tình trạng theo tiêu chí.
- NH3 từ NH4 chỉ tính khi đủ NH4, pH, nhiệt độ, độ mặn và nằm trong miền của công thức. Hệ số salinity/ionic-strength theo SOP của Florida DEP; đơn vị báo cáo NH4 cần được xác nhận trước khi dùng làm quyết định vận hành. Xem [Florida DEP ammonia SOP](https://floridadep.gov/sites/default/files/5-Unionized-Ammonia-SOP_1.pdf#page=12) và [US EPA ammonia criteria](https://www.epa.gov/sites/default/files/2019-02/documents/update-wqc-ammonia-1998.pdf#page=14).

Giá trị gợi ý là hỗ trợ rà soát. Xác nhận đầu dò, đơn vị và kết quả lab trước khi thay đổi vận hành ao/lồng.

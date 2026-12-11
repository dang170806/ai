# AquaWatch AI

Ứng dụng Streamlit cho hệ thống quan trắc thủy sản: nhận diện schema CSV, nội suy chỉ số môi trường, dự báo nhiều bước, phân loại rủi ro riêng cho cá giò/hàu, giải thích và xử lý CSV hàng loạt.

## Cấu trúc dữ liệu

Mặc định ứng dụng tìm dữ liệu ở thư mục cha của project (thư mục `project AI/`): `cá giò/`, `hàu/`, `EEA_coastal_water_quality_v3.csv`, `HK-dataset-final.csv`. Tên cột được ánh xạ từ tiêu đề thực tế, kể cả tiếng Việt và các biến thể viết tắt. Có thể truyền thư mục dữ liệu khác bằng `--data-dir`.

## Cài đặt và chạy

```powershell
cd aquaculture-ai-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data_inspector.py --data-dir ..
python train_all.py
streamlit run app.py
```

Dùng `python train_all.py --use-100k` để huấn luyện mô hình rủi ro với phân vùng 100k. Tập `*_test.csv` chỉ được dùng để đánh giá classifier và mô phỏng trên dashboard.

## Mô hình và hiện vật

- Stage 1: RobustScaler + IterativeImputer/ExtraTrees; benchmark với KNN Imputer trên mask validation.
- Stage 2A: Ridge đa đầu ra dự báo +6h/+12h/+24h từ cửa sổ trễ.
- Stage 2B: Random Forest riêng cho mỗi loài; metric gồm Accuracy, Macro F1, recall lớp rủi ro cao và confusion matrix.
- Stage 2C: feature contribution từ mô hình cây và cảnh báo ngưỡng/khuyến nghị dạng rule-based.
- `models/`: model `.joblib`, `metrics_report.json` và `schema_report.json`.

Ngưỡng tham khảo trong ứng dụng cần được hiệu chỉnh theo vùng nuôi, mùa vụ, phương pháp đo và hướng dẫn chuyên môn địa phương trước khi vận hành thực tế. Kết quả dự báo là hỗ trợ ra quyết định, không thay thế phép đo xác nhận.

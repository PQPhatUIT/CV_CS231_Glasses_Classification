# Phân loại ảnh đeo kính / không đeo kính (CS231)

Đồ án Computer Vision: phân loại nhị phân ảnh chân dung có đeo kính hay không, dựa trên vùng quanh mắt (ROI), so sánh với ảnh toàn mặt. Dữ liệu: MeGlass.

## Cài đặt
    python -m venv .venv
    .venv\Scripts\activate
    pip install -e ".[dev]"

## Chạy test
    pytest -v

## Cấu trúc
- `configs/`: tham số (quy ước V12)
- `src/glasses/`: crops, splits, identity, filtering, meglass, audit
- `tests/`: test cho từng module
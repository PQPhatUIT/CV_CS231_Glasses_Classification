# Glasses Classification – Webcam Demo

Dự án phân loại người đeo kính và không đeo kính sử dụng Computer Vision và Machine Learning.

Demo sử dụng hai mô hình:

- **CNN ResNet18 (ROI):** mô hình học sâu, kết quả chính.
- **HOG-SVM (ROI):** mô hình Machine Learning dùng đặc trưng HOG kết hợp SVM.

Ứng dụng sử dụng webcam để phát hiện khuôn mặt, trích xuất vùng mắt (ROI) và đưa vùng ảnh này vào cả hai mô hình để so sánh kết quả dự đoán.

## 1. Tính năng

- Nhận diện người đeo kính hoặc không đeo kính bằng webcam.
- Phát hiện khuôn mặt và trích xuất vùng mắt bằng MediaPipe.
- Dự đoán bằng CNN ResNet18 và HOG-SVM trên cùng một ROI.
- Hiển thị ảnh webcam và vùng ROI được trích xuất.
- Hiển thị nhãn dự đoán và xác suất của từng mô hình.
- So sánh kết quả giữa hai mô hình.

**Lưu ý:** CNN ResNet18 là mô hình chính. HOG-SVM được sử dụng để đối chiếu kết quả.

## 2. Công nghệ sử dụng

- Python
- PyTorch
- Torchvision
- OpenCV
- MediaPipe
- Scikit-learn
- Gradio
- Joblib

## 3. Cấu trúc thư mục

```text
glasses-classification/
│
├── models/
│   └── bundle/
│       ├── bundle.json
│       ├── cnn_resnet18_roi.pt
│       └── hog_svm_roi.joblib
│
├── src/
│   └── glasses/
│       ├── crops.py
│       ├── landmarks.py
│       ├── predict.py
│       ├── bundle.py
│       └── methods/
│           ├── cnn.py
│           └── hog_svm.py
│
├── face_landmarker.task
├── run_demo.py
├── requirements.txt
└── README.md
```

Một số file khác của dự án được lược bỏ khỏi sơ đồ trên.

## 4. Yêu cầu hệ thống

- Windows 10/11.
- Python tương thích với các thư viện trong `requirements.txt`.
- Webcam hoạt động bình thường.
- Kết nối Internet khi cài đặt thư viện hoặc nếu cần tải tài nguyên bổ sung.

Không cần GPU. Demo có thể chạy bằng CPU.

## 5. Cài đặt và chạy dự án

### Bước 1: Clone repository

Mở PowerShell hoặc Terminal:

```powershell
git clone https://github.com/PQPhatUIT/CV_CS231_Glasses_Classification.git
```

Di chuyển vào thư mục dự án:

```powershell
cd CV_CS231_Glasses_Classification
```

### Bước 2: Tạo môi trường ảo

```powershell
python -m venv .venv
```

Kích hoạt môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell không cho phép kích hoạt môi trường, có thể chạy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Sau đó kích hoạt lại:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Bước 3: Cài đặt thư viện

Nếu repository có file `requirements.txt`, chạy:

```powershell
pip install -r requirements.txt
```

Nếu chưa có file này, có thể cài các thư viện phụ thuộc bằng:

```powershell
pip install torch torchvision gradio mediapipe opencv-python scikit-learn joblib numpy pillow
```

**Lưu ý:** Nên sử dụng phiên bản thư viện tương thích với model và môi trường đã dùng để xây dựng dự án.

### Bước 4: Kiểm tra các file model

Đảm bảo thư mục `models/bundle/` có đủ:

```text
bundle.json
cnn_resnet18_roi.pt
hog_svm_roi.joblib
```

Ngoài ra, file MediaPipe cần có tại thư mục gốc:

```text
face_landmarker.task
```

Các file trên là tài nguyên cần thiết để chạy demo. Không cần huấn luyện lại mô hình.

### Bước 5: Khởi chạy demo

Chạy lệnh:

```powershell
python run_demo.py
```

Nếu cần chỉ định CPU:

```powershell
python run_demo.py --device cpu
```

Khi chạy thành công, Terminal sẽ hiển thị địa chỉ:

```text
http://127.0.0.1:7860
```

Mở địa chỉ này trên trình duyệt để sử dụng ứng dụng.

## 6. Hướng dẫn kiểm thử

### Kiểm thử 1: Người đeo kính

1. Mở ứng dụng.
2. Cho phép trình duyệt truy cập webcam.
3. Đeo kính và nhìn thẳng vào camera.
4. Quan sát ROI vùng mắt.
5. Ghi lại kết quả CNN ResNet18 và HOG-SVM.

Kết quả mong đợi: hai mô hình dự đoán `glasses`.

### Kiểm thử 2: Người không đeo kính

1. Tháo kính.
2. Giữ khoảng cách với camera tương tự lần kiểm thử trước.
3. Quan sát kết quả dự đoán.

Kết quả mong đợi: hai mô hình dự đoán `no_glasses`.

### Kiểm thử 3: Thay đổi góc mặt

- Nhìn thẳng camera.
- Quay đầu nhẹ sang trái và phải.
- Thay đổi khoảng cách với camera.
- Quan sát khả năng phát hiện khuôn mặt và độ ổn định của ROI.

### Kiểm thử 4: Thay đổi điều kiện ánh sáng

- Kiểm thử trong môi trường đủ sáng.
- Kiểm thử trong môi trường ánh sáng yếu.
- Kiểm thử khi có ánh sáng chiếu trực tiếp vào kính.

Ghi nhận những trường hợp mô hình dự đoán sai hoặc không ổn định.

## 7. Cấu hình mô hình

Các thông số được lưu trong `models/bundle/bundle.json`.

Ngưỡng dự đoán hiện tại:

| Model | Threshold |
|---|---:|
| CNN ResNet18 | 0.80 |
| HOG-SVM | 0.52 |

Thông số ROI:

| Tham số | Giá trị |
|---|---:|
| up | 0.8 |
| down | 1.0 |
| half_w | 1.5 |
| out_w | 320 |

Không nên tự ý thay đổi các thông số này khi kiểm thử nếu muốn giữ nguyên cấu hình ban đầu.

## 8. Một số lỗi thường gặp

### Lỗi không tìm thấy module

Ví dụ:

```text
ModuleNotFoundError: No module named 'gradio'
```

Kiểm tra môi trường ảo đã được kích hoạt chưa:

```powershell
.\.venv\Scripts\Activate.ps1
```

Sau đó cài thư viện còn thiếu.

### Lỗi không tìm thấy model

Kiểm tra thư mục:

```text
models/bundle/
```

Đảm bảo các file model và `bundle.json` tồn tại đúng vị trí.

### Lỗi không mở được webcam

- Kiểm tra webcam có đang được ứng dụng khác sử dụng không.
- Kiểm tra quyền truy cập camera của trình duyệt.
- Thử tải lại trang demo.

### Cảnh báo InconsistentVersionWarning

Có thể xuất hiện cảnh báo khi mở model HOG-SVM được lưu bằng phiên bản scikit-learn khác với phiên bản đang cài đặt.

Cảnh báo này không đồng nghĩa với việc model chắc chắn không hoạt động. Tuy nhiên, cần kiểm thử dự đoán thực tế để xác nhận tính tương thích.

### Lỗi khi load CNN trên thiết bị

Thử chạy bằng CPU:

```powershell
python run_demo.py --device cpu
```

## 9. Lưu ý khi kiểm thử

Để kết quả kiểm thử có ý nghĩa:

- Không chỉ kiểm tra một người hoặc một lần dự đoán.
- Thử nhiều người với kiểu kính khác nhau.
- Thử cả trường hợp có kính và không có kính.
- Ghi nhận trường hợp hai mô hình dự đoán khác nhau.
- Chụp ảnh giao diện khi xuất hiện dự đoán sai để phục vụ việc phân tích.

Kết quả trên webcam thực tế có thể khác kết quả đánh giá trên tập test do khác biệt về camera, ánh sáng, góc mặt và chất lượng ảnh đầu vào.

## 10. Thông tin dự án

**Repository:** [CV_CS231_Glasses_Classification](https://github.com/PQPhatUIT/CV_CS231_Glasses_Classification)

**Mục tiêu:** Xây dựng và so sánh hai phương pháp nhận diện kính mắt bằng Computer Vision:

- CNN ResNet18.
- HOG-SVM.

Dự án phục vụ mục đích học tập và nghiên cứu trong môn Computer Vision.

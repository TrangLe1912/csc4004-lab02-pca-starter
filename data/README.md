# Nguồn dữ liệu

## Student Performance Factors

- Nguồn gốc: [Student Performance Factors – Lainguyn](https://www.kaggle.com/datasets/lainguyn/student-performance-factors).
- Bản CSV tiếp nối nguồn tải của [Lab 1](https://github.com/TrangLe1912/ml-lab01-student-performance-starter), lấy từ [bản sao hsmanik](https://github.com/hsmanik/Student_performance_factors/blob/main/StudentPerformanceFactors.csv).
- Bản đi kèm: 6.607 dòng, 20 cột; SHA-256 `355c3cc1c45c0f9fa1c0cf4d3d6ace13297df96dbbf1155e1b1d329bf1d38afb`.
- Không sửa giá trị trong CSV. Sáu đầu vào và `Exam_Score` không có giá trị thiếu ở bản này. Các cột khác vẫn có thể thiếu.
- `Exam_Score` có giá trị 101. Giữ nguyên, ghi nhận như một điểm cần làm rõ về dữ liệu; không tự ý cắt về 100 hoặc xóa dòng.
- Không diễn giải tương quan hay hệ số PCA thành quan hệ nhân quả.

| Cột | Vai trò trong Lab 2 | Ý nghĩa theo tên biến của nguồn |
|---|---|---|
| Hours_Studied | Đầu vào | Thời lượng học mỗi tuần |
| Attendance | Đầu vào | Tỷ lệ tham dự (%) |
| Sleep_Hours | Đầu vào | Số giờ ngủ trung bình mỗi đêm |
| Previous_Scores | Đầu vào | Điểm trước đó |
| Tutoring_Sessions | Đầu vào | Số buổi học bổ trợ |
| Physical_Activity | Đầu vào | Thời lượng hoạt động thể chất mỗi tuần |
| Exam_Score | Chỉ dùng tô màu | Điểm thi; không đưa vào PCA hoặc huấn luyện mô hình ở phần A |

Đây là lựa chọn 6 biến cho bài thực nghiệm, không tuyên bố đây là toàn bộ đầu vào đã dùng ở mọi lab của học phần.

## Breast Cancer Wisconsin (Diagnostic)

- Dùng `sklearn.datasets.load_breast_cancer(as_frame=True)`: dữ liệu đi kèm gói scikit-learn, không tải mạng lúc chạy bài.
- 569 mẫu, 30 đặc trưng số. [Nguồn UCI và thông tin tác giả](https://doi.org/10.24432/C5DW2B).
- Mã hóa gốc sklearn: `0 = malignant`, `1 = benign`. Hàm hỗ trợ đổi thành **`1 = ác tính`, `0 = lành tính`**; có 212 mẫu ác tính và 357 mẫu lành tính.
- Nhãn dùng để tô màu và huấn luyện Logistic Regression ở phần B; không đưa vào scaler/PCA. Bài thực hành dùng để học phương pháp; kết quả trên phép chia nhỏ này không chứng minh hiệu quả chẩn đoán ngoài thực tế.

## Tài liệu kỹ thuật

- [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [load_breast_cancer](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
- [Tránh rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

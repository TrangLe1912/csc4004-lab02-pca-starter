# Rubric Lab 2 — 10 điểm

| Phần | Điểm | Minh chứng để đạt trọn điểm |
|---|---:|---|
| A1. Tiếp nối dữ liệu và chia tập | 1,0 | Đúng 6 đầu vào/target; không có target trong X; phân biệt vai trò train/validation/test và ghi nhận thang đo |
| A2. Chuẩn hóa đúng | 1,0 | Fit scaler trên train; transform validation/test; giải thích trung bình/std train và vì sao validation không nhất thiết bằng 0/1 |
| A3. Phương sai và số PC | 1,5 | PCA fit trên train đã chuẩn hóa; tính đúng tỷ lệ 2 PC và số PC đạt 95%; đọc đúng hai biểu đồ |
| A4. Chiếu và diễn giải | 1,5 | Biểu đồ PC1–PC2 tô màu điểm thi; hệ số của 6 biến trong PC1/PC2; không đồng nhất PC với một biến hoặc suy luận nhân quả |
| A5. Thực nghiệm hồi quy | 1,5 | Đủ 3 cấu hình trên validation; chọn theo MAE; final fit train+val và test đúng quy trình; nhận xét có MAE/R² |
| B1–B3. Vận dụng Breast Cancer | 2,0 | Đúng mã nhãn; stratify; PCA/biểu đồ/bảng validation và test; chọn theo recall rồi F1; đọc FN và recall từ confusion matrix |
| C. Kết luận và khả năng tái lập | 1,5 | Trả lời 3 câu có số liệu từ cả hai bộ; notebook chạy lại đầy đủ; thông tin SV và bảng CSV hoàn chỉnh |
| **Tổng** | **10,0** | |

Chấm theo minh chứng trong từng phần, cho điểm thành phần khi làm đúng một phần. Không chấm theo mức accuracy/MAE cao thấp hay yêu cầu PCA phải thắng Baseline.

Nếu dùng target trong PCA, fit scaler/PCA trước khi chia hoặc chọn bằng test: phần thực nghiệm liên quan chưa đáp ứng yêu cầu; đánh giá lại theo phần thực hiện đúng. Không tự động cho 0 toàn bài vì một lỗi.

Kết quả kiểm tra tự động chỉ hỗ trợ phát hiện lỗi; giảng viên đánh giá nhận xét và sự phù hợp giữa số liệu với kết luận.

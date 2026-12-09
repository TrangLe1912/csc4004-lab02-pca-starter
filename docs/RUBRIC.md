# Rubric Lab 2 — 10 điểm

| Phần | Điểm | Minh chứng để đạt trọn điểm |
|---|---:|---|
| A1. Tiếp nối dữ liệu và chia tập | 1,0 | Đúng 6 biến số; Exam_Score chỉ tô màu, không có trong X; chia tập đúng và ghi nhận thang đo/chất lượng dữ liệu |
| A2. Chuẩn hóa đúng | 1,0 | Fit scaler trên train; transform validation/test; giải thích mean/std train và vì sao các tập khác không nhất thiết bằng 0/1 |
| A3. Phương sai và số PC | 1,5 | PCA fit trên train đã chuẩn hóa; tính đúng tỷ lệ 2 PC và số PC nhỏ nhất đạt 95%; đọc đúng hai biểu đồ |
| A4. Chiếu và diễn giải | 1,5 | Biểu đồ PC1–PC2 tô màu điểm thi; bảng hệ số 6 biến trong PC1/PC2; không đồng nhất PC với biến gốc hoặc suy luận nhân quả |
| A5. Mức giảm chiều và phương sai | 1,5 | Đủ Original/PCA-2/PCA-95; đúng số chiều, phương sai giữ lại, tỷ lệ giảm chiều; nhận xét giới hạn biểu đồ 2D; không cần mô hình dự đoán điểm thi |
| B1–B3. PCA và Logistic Regression | 2,0 | Đúng nhãn/stratify; PCA và biểu đồ; cùng Logistic Regression trên 3 cấu hình; chọn bằng recall rồi F1 validation; fit lại train+val và đọc test/FN đúng |
| C. Kết luận và khả năng tái lập | 1,5 | Trả lời 3 câu có số liệu; phân biệt phương sai với khả năng phân loại; giải thích vai trò Exam_Score; notebook chạy lại, thông tin SV, 6 CSV và 1 JSON đầy đủ |
| **Tổng** | **10,0** | |

Chấm theo minh chứng từng phần; cho điểm thành phần khi làm đúng một phần. Không chấm theo mức accuracy/F1 cao thấp hoặc yêu cầu PCA phải thắng Baseline.

Nếu đưa điểm/nhãn vào scaler/PCA, fit trước khi chia hoặc chọn bằng test: phần liên quan chưa đáp ứng yêu cầu; đánh giá theo phần thực hiện đúng, không tự động cho 0 toàn bài.

Kiểm tra tự động hỗ trợ phát hiện lỗi; giảng viên chấm chất lượng nhận xét và sự phù hợp giữa số liệu với kết luận.

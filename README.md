# CSC4004 · Lab 2 — Chuẩn hóa và giảm chiều bằng PCA

**Học phần:** Học máy · **Lớp:** KHMT 18-01 · **Thời lượng gợi ý:** 150 phút  
**Case study chính:** DNU Learning Analytics — Student Performance Factors  
**Vận dụng:** Breast Cancer Wisconsin (Diagnostic)

> Có thể dùng ít chiều hơn mà vẫn giữ được bao nhiêu thông tin và khả năng dự đoán?

Lab 1 giúp nhóm hiểu và kiểm tra dữ liệu học tập. Trong Lab 2, nhóm thử nén **6 đặc trưng số** thành các thành phần chính, rồi kiểm tra ảnh hưởng tới dự đoán `Exam_Score`. Sau đó chuyển cùng quy trình sang bài toán phân loại với **30 đặc trưng** của Breast Cancer. Hai bộ dữ liệu có mục tiêu và chỉ số đánh giá riêng.

## Mục tiêu

1. Phân biệt chuẩn hóa, giảm chiều và dự đoán.
2. Fit scaler/PCA trên train, áp dụng lại cho validation/test mà không học từ chúng.
3. Đọc phương sai giải thích, phương sai tích lũy và hệ số của các PC.
4. So sánh Baseline, PCA-2, PCA-95 bằng validation trước khi mở test.
5. Dùng số liệu để giải thích vì sao PCA có thể giúp hoặc làm giảm chất lượng dự đoán.

## Bắt đầu

Clone **repo cá nhân được giảng viên cấp**, rồi mở terminal tại thư mục repo. Python khuyến nghị 3.12, có thể dùng lại môi trường Lab 1:

```bash
conda activate machine_learning
python -m pip install -r requirements.txt
python -m ipykernel install --user --name machine_learning --display-name "Python (machine_learning)"
jupyter notebook
```

Nếu chưa có môi trường, tạo trước bằng `conda create -n machine_learning python=3.12`.

Trong Jupyter/VS Code, mở **`Lab02_PCA.ipynb`** và chọn kernel vừa tạo. Không cần tải dữ liệu: Student Performance đi kèm repo; Breast Cancer đi kèm scikit-learn.

Nếu dùng `venv`, xem [hướng dẫn Windows và macOS/Linux](docs/SETUP.md). Không cần dùng cả conda lẫn venv.

## Em sẽ làm gì?

| Nhiệm vụ | Nội dung | Sản phẩm | Phút |
|---|---|---|---:|
| A1 | Tiếp nối Lab 1: đầu vào, target, thang đo, chia tập | Bảng kiểm tra và nhận xét | 15 |
| A2 | Fit StandardScaler trên train | Kiểm tra trung bình/độ lệch chuẩn | 15 |
| A3 | Fit PCA, tìm số PC giữ ≥95% phương sai | Bảng và biểu đồ phương sai | 20 |
| A4 | Chiếu về PC1–PC2, đọc hệ số | Biểu đồ điểm và bảng hệ số | 25 |
| A5 | So sánh ba cấu hình, chốt bằng validation rồi đánh giá test | Hai bảng kết quả hồi quy | 25 |
| B1–B3 | Chuyển quy trình sang Breast Cancer, đọc lỗi bỏ sót | Biểu đồ, bảng, confusion matrix | 35 |
| C | So sánh hai case study và kết luận | 3 câu trả lời có số liệu | 15 |

**Mã KNN và tính chỉ số đã được cung cấp** trong `src/lab_utils.py`. Không cần tìm k, không cần thử thêm thuật toán. Hoàn thiện các ô `TODO[...]`, thay `None` bằng mã của em và xóa dấu TODO khi xong. Mỗi nhiệm vụ có ô nhận xét riêng.

## Thiết kế thực nghiệm cố định

| Thành phần | Student Performance | Breast Cancer |
|---|---|---|
| Đầu vào | 6 biến số ghi trong notebook | 30 đặc trưng số |
| Target | `Exam_Score`, giá trị liên tục | `1 = ác tính`, `0 = lành tính` |
| Bài toán | Hồi quy | Phân loại |
| Mô hình cung cấp | KNN Regressor, k=7 | KNN Classifier, k=7 |
| Chia dữ liệu | Khoảng 60/20/20, seed=42 | Khoảng 60/20/20, seed=42, stratify nhãn |
| Cấu hình | StandardScaler → KNN; thêm PCA-2 hoặc PCA-95 | Cùng ba cấu hình |
| Chọn bằng validation | MAE thấp nhất | Recall lớp ác tính cao nhất, rồi F1 cao nhất |
| Báo cáo | MAE, R² | Accuracy, F1 ác tính, recall ác tính, confusion matrix |

Nếu hòa hoàn toàn, ưu tiên cấu hình xuất hiện trước: Baseline → PCA-2 → PCA-95. Không so MAE của bộ dữ liệu này với F1 của bộ kia.

1. Chia tập **trước khi** fit scaler/PCA. Các biểu đồ khám phá PCA chỉ dùng **train**; nhãn chỉ dùng tô màu sau phép chiếu.
2. Dùng **train** để fit cả ba pipeline và **validation** để so sánh/chọn cấu hình.
3. Ghi cấu hình đã chọn và lý do. Sau đó fit mới **Baseline + cấu hình đã chọn** trên **train+validation**; đánh giá test ở bước cuối. Nếu chọn Baseline, hai dòng test sẽ trùng là bình thường.
4. PCA-95 có thể giữ số PC khác sau khi fit lại train+validation. Báo cáo số chiều của đúng giai đoạn; không xem đó là lỗi.
5. Khi đã xem test, không quay lại đổi k, số PC, luật chọn hoặc seed để cải thiện điểm test.

**PCA-95 là 95% phương sai, không phải 95% accuracy.** Một PC thường là tổ hợp của nhiều biến gốc. Hệ số đổi dấu đồng thời không làm thay đổi trục PCA; dấu không nói lên tác động nhân quả.

Nếu PCA giữ toàn bộ chiều, khoảng cách Euclidean được bảo toàn về mặt toán học. Kết quả KNN vẫn có thể chênh rất nhỏ khi nhiều mẫu hòa khoảng cách ở ranh giới k láng giềng và phép tính dấu phẩy động làm đổi mẫu được chọn. Không diễn giải chênh lệch rất nhỏ đó thành lợi ích đáng kể của giảm chiều.

## Nộp bài

Điền họ tên, MSSV, lớp ở đầu notebook. Chạy **Restart Kernel → Run All**, lưu notebook có output và đủ nhận xét; giữ nguyên tên file. Notebook tự xuất các bảng CSV vào `outputs/` sau khi hoàn thiện A5/B3.

Kiểm tra trước khi push:

```bash
python scripts/check_submission.py
git add Lab02_PCA.ipynb outputs/
git commit -m "Complete CSC4004 Lab 2 PCA"
git push
```

Không nộp PDF riêng; không sửa CSV gốc hoặc đưa `Exam_Score` vào X. Deadline theo thông báo của giảng viên.

## Kiểm tra tự động

```bash
python -m unittest discover -s tests -v
python scripts/run_notebook.py
```

- Các lệnh trên kiểm tra mã hỗ trợ và việc notebook chạy được. **Notebook khung vẫn chạy được khi còn TODO; chạy được chưa có nghĩa đã làm xong.**
- `check_submission.py` còn kiểm tra thông tin, phần bỏ trống và một số điều kiện của scaler/PCA/kết quả. Kiểm tra tự động không chấm thay chất lượng lập luận.
- GitHub Actions chạy kiểm tra kỹ thuật và báo tình trạng hoàn thiện. Ở repo khung, còn TODO được báo là **INCOMPLETE**, không phải bài đạt yêu cầu. Khi nộp, lệnh kiểm tra không có `--advisory` phải thành công.
- Notebook đã chạy để kiểm tra được lưu ở `artifacts/`; file nộp vẫn là notebook chính đã lưu output.

Xem thêm [rubric 10 điểm](docs/RUBRIC.md), [nguồn dữ liệu](data/README.md).

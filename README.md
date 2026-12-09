# CSC4004 · Lab 2 — Chuẩn hóa và giảm chiều bằng PCA

**Học phần:** Học máy · **Lớp:** KHMT 18-01 · **Thời lượng gợi ý:** 150 phút  
**Case study chính:** DNU Learning Analytics — Student Performance Factors  
**Vận dụng:** Breast Cancer Wisconsin (Diagnostic)

> Có thể dùng ít chiều hơn mà vẫn giữ được bao nhiêu thông tin và khả năng dự đoán?

Lab 1 giúp nhóm hiểu và kiểm tra dữ liệu học tập. Trong Lab 2, nhóm khám phá PCA trên **6 đặc trưng số** của Student Performance; `Exam_Score` chỉ dùng để tô màu. Sau đó vận dụng sang **30 đặc trưng** Breast Cancer và dùng **Logistic Regression (hồi quy logit) đã học** để đo tác động của PCA tới phân loại.

## Mục tiêu

1. Phân biệt chuẩn hóa, giảm chiều, trực quan hóa và phân loại.
2. Fit scaler/PCA trên train, áp dụng lại cho validation/test mà không học từ chúng.
3. Đọc phương sai giải thích, phương sai tích lũy và hệ số của các PC.
4. Báo cáo mức giảm chiều và phương sai giữ lại trên Student Performance.
5. So sánh cùng Logistic Regression trước/sau PCA trên Breast Cancer; chọn bằng validation trước khi đánh giá test.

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
| A5 | So sánh số chiều và phương sai Original/PCA-2/PCA-95 | Bảng tổng hợp và nhận xét | 15 |
| B1–B3 | PCA và Logistic Regression trên Breast Cancer | Biểu đồ, bảng validation/test, confusion matrix | 45 |
| C | So sánh hai case study và kết luận | 3 câu trả lời có số liệu | 15 |

**Mã Logistic Regression và tính chỉ số được cung cấp** trong `src/lab_utils.py`. Sinh viên tập trung vào chuẩn hóa, PCA và diễn giải. Hoàn thiện các ô `TODO[...]`, thay `None` bằng mã của em và xóa dấu TODO khi xong.

## Thiết kế thực nghiệm cố định

| Thành phần | Student Performance | Breast Cancer |
|---|---|---|
| Đầu vào PCA | 6 biến số ghi trong notebook | 30 đặc trưng số |
| Vai trò điểm/nhãn | `Exam_Score` liên tục, chỉ tô màu | `1 = ác tính`, `0 = lành tính`; tô màu và huấn luyện phân loại |
| Trọng tâm | Khám phá PCA, phương sai, hệ số, mức giảm chiều | PCA và tác động đến Logistic Regression |
| Chia dữ liệu | Khoảng 60/20/20, seed=42; luyện fit/transform | Khoảng 60/20/20, seed=42, stratify nhãn |
| So sánh | Original, PCA-2, PCA-95 trên PCA fit ở train | StandardScaler → Logistic Regression, thêm PCA-2 hoặc PCA-95 |
| Chọn cấu hình dự đoán | Không có | Recall ác tính validation cao nhất, rồi F1 cao nhất |
| Báo cáo | Phương sai giữ lại, số PC, mức giảm chiều, biểu đồ | Phương sai, số PC, Accuracy, F1/recall ác tính, confusion matrix |

`Exam_Score` là biến liên tục nên không dùng Logistic Regression để dự đoán trực tiếp; không tự đổi điểm thành nhãn đạt/trượt. Phần A không huấn luyện mô hình dự đoán.

Với Breast Cancer, giữ cố định **L2, C=1, solver=lbfgs, max_iter=3000, class_weight=None, ngưỡng phân loại 0.5**. Ba cấu hình chỉ khác bước PCA. Nếu hòa hoàn toàn, ưu tiên Baseline → PCA-2 → PCA-95. Đây là luật cho thực nghiệm lớp học, không phải tiêu chuẩn chẩn đoán.

1. Chia tập **trước khi** fit scaler/PCA. Các biểu đồ khám phá PCA chỉ dùng **train**; điểm/nhãn chỉ dùng tô màu sau phép chiếu. Nhãn không đi vào scaler/PCA.
2. Phần A: fit PCA trên train để phân tích phương sai và mức giảm chiều; dùng cùng scaler transform các tập còn lại, không chọn cấu hình theo điểm thi.
3. Phần B: fit cả ba pipeline bằng train, so sánh/chọn bằng validation. Ghi lựa chọn và lý do trước khi mở test.
4. Fit mới **Baseline + cấu hình đã chọn** trên train+validation rồi đánh giá test. Nếu chọn Baseline, hai dòng test trùng là bình thường. PCA-95 có thể giữ số PC khác sau khi fit lại; báo số chiều đúng giai đoạn.
5. Sau khi xem test, không đổi số PC, tham số mô hình, ngưỡng, luật chọn hay seed để cải thiện điểm test.

**PCA-95 là giữ ít nhất 95% phương sai, không phải đạt 95% accuracy.** Phương sai lớn không đảm bảo chứa thông tin phân biệt lớp. PC là tổ hợp của các biến; không diễn giải hệ số thành quan hệ nhân quả. Nếu PCA-95 giữ cả 6 PC ở phần A, kết luận đúng là chưa giảm được chiều ở ngưỡng đó.

## Nộp bài

Điền họ tên, MSSV, lớp ở đầu notebook. Chạy **Restart Kernel → Run All**, lưu notebook có output và đủ nhận xét; giữ nguyên tên file. Notebook tự xuất các bảng CSV vào `outputs/` sau khi hoàn thiện A5/B3: **6 CSV và 1 JSON** (danh sách ở cuối notebook).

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

# Mở bài thực hành

## Cách 1 — Dùng lại conda của Lab 1

Mở Anaconda Prompt trên Windows, Terminal trên macOS/Linux, rồi chuyển vào thư mục repo cá nhân:

```bash
conda activate machine_learning
python -m pip install -r requirements.txt
python -m ipykernel install --user --name machine_learning --display-name "Python (machine_learning)"
jupyter notebook
```

Chọn kernel `Python (machine_learning)` trong notebook. Nếu chưa có môi trường, chạy `conda create -n machine_learning python=3.12` trước.

## Cách 2 — venv

Yêu cầu Python 3.10–3.12; khuyến nghị 3.12.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name csc4004-lab02 --display-name "CSC4004 Lab02"
.\.venv\Scripts\python.exe -m notebook
```

Các lệnh gọi trực tiếp Python của venv, không cần đổi ExecutionPolicy. Khi chạy các lệnh kiểm tra ở README, thay `python` bằng `.\.venv\Scripts\python.exe`.

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name csc4004-lab02 --display-name "CSC4004 Lab02"
python -m notebook
```

## Nếu có lỗi

- `ModuleNotFoundError`: kiểm tra kernel có trỏ tới môi trường vừa cài không. Chạy `import sys; print(sys.executable)` trong notebook.
- Không tìm thấy `src`: chạy notebook từ thư mục repo, không chỉ tải một mình file `.ipynb`.
- Không tìm thấy CSV: kiểm tra còn thư mục `data/`, không đổi tên CSV. Bộ dữ liệu đã có sẵn, không cần Kaggle token.
- Lỗi khi chạy lại giữa chừng: dùng Restart Kernel → Run All để chạy theo thứ tự.
- Repo private hiện 404: đăng nhập đúng GitHub được cấp quyền và chấp nhận lời mời trước khi clone.
- Không dùng các đường dẫn ổ đĩa cá nhân trong bài. Thư mục repo có thể đặt ở vị trí bất kỳ miễn giữ nguyên cấu trúc bên trong.

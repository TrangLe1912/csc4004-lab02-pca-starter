"""Chạy notebook bằng kernel sạch và giữ bản đã chạy trong artifacts/."""
import argparse
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def execute_notebook(path=None, kernel=None, output=None, extra_code=None):
    path = Path(path) if path else ROOT / "Lab02_PCA.ipynb"
    output = Path(output) if output else ROOT / "artifacts" / "Lab02_PCA_executed.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    if extra_code:
        notebook.cells.append(nbformat.v4.new_code_cell(extra_code))
    client = NotebookClient(
        notebook, timeout=180, kernel_name=kernel or "python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    if kernel is None:
        # Dùng đúng Python chạy script, tránh kernel mặc định trỏ nhầm môi trường.
        manager = client.create_kernel_manager()
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        manager.kernel_spec.env = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, output)
    print("Notebook chạy thành công:", output)
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kernel", help="Tên kernel cụ thể; mặc định dùng Python đang chạy script")
    args = parser.parse_args()
    execute_notebook(args.notebook, args.kernel, args.output)

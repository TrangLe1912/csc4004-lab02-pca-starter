"""Mã được cung cấp sẵn; sinh viên hoàn thiện PCA trong notebook.

Student Performance chỉ dùng để khám phá PCA. Với Breast Cancer, scaler,
PCA và Logistic Regression nằm trong Pipeline và chỉ fit trên tập được phép.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = [
    "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
    "Tutoring_Sessions", "Physical_Activity",
]
CONFIGS = {"Baseline": None, "PCA-2": 2, "PCA-95": 0.95}
ROOT = Path(__file__).resolve().parents[1]


def load_student_data(path=None):
    """Giữ nguyên CSV gốc; chỉ chọn 6 đầu vào số cho thực nghiệm này."""
    path = Path(path) if path else ROOT / "data" / "StudentPerformanceFactors.csv"
    df = pd.read_csv(path)
    required = FEATURES + ["Exam_Score"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")
    if df[required].isna().any().any():
        raise ValueError("6 đầu vào/target có giá trị thiếu; kiểm tra đúng CSV đi kèm.")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Dữ liệu chứa giá trị không hữu hạn.")
    return df, df[FEATURES].copy(), df["Exam_Score"].copy()


def load_cancer_data():
    """sklearn: 0=malignant, 1=benign; lab đổi thành 1=ác tính, 0=lành tính."""
    data = load_breast_cancer(as_frame=True)
    X = data.data.copy()
    y = (data.target == 0).astype(int).rename("malignant")
    return X, y


def split_data(X, y, classification=False):
    """Khoảng 60/20/20; hồi quy không stratify điểm số liên tục."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED,
        stratify=y if classification else None,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=SEED,
        stratify=y_dev if classification else None,
    )
    return {"X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test}


def make_model(n_components=None):
    """Phân loại Breast Cancer bằng Logistic Regression đã học.

    Giữ cố định L2, C=1, lbfgs, max_iter=3000, ngưỡng predict=0.5.
    Ba cấu hình chỉ khác bước PCA; không tìm siêu tham số trong lab này.
    """
    steps = [("scale", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, svd_solver="full")))
    steps.append(("model", LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=3000,
        class_weight=None, random_state=SEED,
    )))
    return Pipeline(steps)


def metric_values(y_true, y_pred):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "F1_malignant": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
            "Recall_malignant": recall_score(y_true, y_pred, pos_label=1, zero_division=0)}


def model_dimensions(model):
    return int(model.named_steps["pca"].n_components_) if "pca" in model.named_steps else int(model.n_features_in_)


def compare_candidates(X_train, y_train, X_val, y_val, configs):
    """Chỉ nhận train và validation; không có tham số test."""
    rows, models = [], {}
    for name, n_components in configs.items():
        model = make_model(n_components).fit(X_train, y_train)
        pred = model.predict(X_val)
        rows.append({"Config": name, "n_components": model_dimensions(model),
                     **metric_values(y_val, pred)})
        models[name] = model
    return pd.DataFrame(rows), models


def choose_config(table):
    """Recall ác tính cao nhất, rồi F1; nếu hòa giữ cấu hình đứng trước.

    Đây là luật cho thực nghiệm lớp học, không phải quy tắc triển khai y khoa.
    """
    ordered = table.sort_values(["Recall_malignant", "F1_malignant"],
                                ascending=[False, False], kind="stable")
    return str(ordered.iloc[0]["Config"])


def evaluate_final(parts, models, selected_name):
    """Sau khi chốt cấu hình: clone, fit train+val, đánh giá test.

    So sánh Baseline và cấu hình đã chọn (có thể chính là Baseline).
    Không sửa models đã fit trên train để giữ được bằng chứng validation.
    """
    if selected_name not in models:
        raise ValueError("Chưa chọn cấu hình có trong bảng validation")
    X_dev = pd.concat([parts["X_train"], parts["X_val"]])
    y_dev = pd.concat([parts["y_train"], parts["y_val"]])
    rows, fitted, predictions = [], {}, {}
    for role, name in [("Baseline", "Baseline"), ("Selected", selected_name)]:
        model = clone(models[name]).fit(X_dev, y_dev)
        pred = model.predict(parts["X_test"])
        rows.append({"Role": role, "Config": name,
                     "n_components": model_dimensions(model),
                     **metric_values(parts["y_test"], pred)})
        fitted[role], predictions[role] = model, pred
    return pd.DataFrame(rows), fitted, predictions


def variance_table(pca):
    ratios = pca.explained_variance_ratio_
    return pd.DataFrame({"PC": np.arange(1, len(ratios) + 1),
                         "explained_variance_ratio": ratios,
                         "cumulative_variance": np.cumsum(ratios)})


def plot_variance(pca, title):
    import matplotlib.pyplot as plt
    table = variance_table(pca)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].bar(table["PC"], table["explained_variance_ratio"], color="#2563eb")
    axes[0].set(xlabel="Thành phần chính", ylabel="Tỷ lệ phương sai", title="Từng PC")
    axes[1].plot(table["PC"], table["cumulative_variance"], marker="o", markersize=3)
    axes[1].axhline(0.95, color="#dc2626", linestyle="--", label="95%")
    axes[1].set(xlabel="Số PC", ylabel="Phương sai tích lũy", ylim=(0, 1.05))
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_projection(Z, y, title, classification=False):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    if classification:
        values = np.asarray(y)
        for label, color, name in [(0, "#2563eb", "Lành tính (0)"), (1, "#dc2626", "Ác tính (1)")]:
            mask = values == label
            ax.scatter(Z[mask, 0], Z[mask, 1], s=16, alpha=0.6, c=color, label=name)
        ax.legend()
    else:
        points = ax.scatter(Z[:, 0], Z[:, 1], c=np.asarray(y), cmap="viridis", s=12, alpha=0.7)
        fig.colorbar(points, ax=ax, label="Exam_Score (chỉ dùng tô màu)")
    ax.set(xlabel="PC1", ylabel="PC2", title=title)
    fig.tight_layout()
    return fig


def plot_confusion(y_true, y_pred):
    from sklearn.metrics import ConfusionMatrixDisplay
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return ConfusionMatrixDisplay(matrix, display_labels=["Lành tính (0)", "Ác tính (1)"]).plot(cmap="Blues")

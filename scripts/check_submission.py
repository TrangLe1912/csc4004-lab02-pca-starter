"""Kiểm tra phần bỏ trống và điều kiện kỹ thuật, không thay chấm nhận xét."""
import argparse
import os
from pathlib import Path
import re
import sys

import nbformat
from run_notebook import execute_notebook, ROOT


# Chạy trong chính kernel sau các cell bài làm, để kiểm tra các đối tượng thật.
VERIFY_CODE = r'''
from sklearn.base import clone
from src.lab_utils import CONFIGS, metric_values, model_dimensions

assert list(X_sp.columns) == FEATURES and 'Exam_Score' not in X_sp.columns
pd.testing.assert_series_equal(y_sp, df_sp['Exam_Score'])
assert X_bc.shape == (569, 30)
assert y_bc.value_counts().to_dict() == {0: 357, 1: 212}
assert configs_sp == CONFIGS and configs_bc == CONFIGS

for X, y, parts, classification in [(X_sp, y_sp, sp_parts, False), (X_bc, y_bc, bc_parts, True)]:
    expected = split_data(X, y, classification=classification)
    for key in expected:
        if key.startswith('X'):
            pd.testing.assert_frame_equal(parts[key], expected[key])
        else:
            pd.testing.assert_series_equal(parts[key], expected[key])
    ids = [set(parts['X_' + key].index) for key in ['train', 'val', 'test']]
    assert not(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), 'Các tập bị trùng mẫu'

for parts, scaler, Z, pca, keep2, n95, coords in [
    (sp_parts, scaler_sp, Z_train_sp, pca_sp, sp_keep2, sp_n95, coords_sp),
    (bc_parts, scaler_bc, Z_train_bc, pca_bc, bc_keep2, bc_n95, coords_bc),
]:
    X_train = parts['X_train']
    assert int(scaler.n_samples_seen_) == len(X_train), 'Scaler phải fit đúng train'
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))
    np.testing.assert_allclose(scaler.var_, X_train.var(axis=0, ddof=0))
    np.testing.assert_allclose(Z, scaler.transform(X_train))
    assert pca.n_samples_ == len(X_train), 'PCA phải fit đúng train'
    expected_pca = PCA(svd_solver='full').fit(Z)
    np.testing.assert_allclose(pca.explained_variance_ratio_, expected_pca.explained_variance_ratio_)
    np.testing.assert_allclose(pca.mean_, Z.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(keep2, pca.explained_variance_ratio_[:2].sum())
    assert n95 == int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), .95) + 1)
    np.testing.assert_allclose(coords, pca.transform(Z)[:, :2])
np.testing.assert_allclose(Z_val_sp, scaler_sp.transform(sp_parts['X_val']))
np.testing.assert_allclose(weights_sp.to_numpy(), pca_sp.components_[:2].T)
assert list(weights_sp.index) == FEATURES

for prefix, parts, table, models, selected, final_table, finals, predictions, task in [
    ('student_performance', sp_parts, sp_val, sp_models, selected_sp, sp_test, sp_final_models, sp_predictions, 'regression'),
    ('breast_cancer', bc_parts, bc_val, bc_models, selected_bc, bc_test, bc_final_models, bc_predictions, 'classification'),
]:
    assert list(table['Config']) == list(CONFIGS)
    assert selected == choose_config(table, task), 'Chọn cấu hình phải căn cứ validation'
    for _, row in table.iterrows():
        model = models[row['Config']]
        np.testing.assert_allclose(model.named_steps['scale'].mean_, parts['X_train'].mean(axis=0))
        assert int(model.named_steps['scale'].n_samples_seen_) == len(parts['X_train'])
        expected_pca = CONFIGS[row['Config']]
        assert ('pca' in model.named_steps) == (expected_pca is not None)
        if expected_pca is not None:
            assert model.named_steps['pca'].n_components == expected_pca
        assert row['n_components'] == model_dimensions(model)
        for metric, value in metric_values(parts['y_val'], model.predict(parts['X_val']), task).items():
            np.testing.assert_allclose(row[metric], value)
    assert list(final_table['Role']) == ['Baseline', 'Selected']
    assert list(final_table['Config']) == ['Baseline', selected]
    X_dev = pd.concat([parts['X_train'], parts['X_val']])
    for _, row in final_table.iterrows():
        role = row['Role']
        final = finals[role]
        assert int(final.named_steps['scale'].n_samples_seen_) == len(X_dev)
        np.testing.assert_allclose(final.named_steps['scale'].mean_, X_dev.mean(axis=0))
        np.testing.assert_allclose(predictions[role], final.predict(parts['X_test']))
        for metric, value in metric_values(parts['y_test'], predictions[role], task).items():
            np.testing.assert_allclose(row[metric], value)
    for stage, data in [('validation', table), ('test', final_table)]:
        saved = pd.read_csv(OUTPUT / f'{prefix}_{stage}.csv')
        pd.testing.assert_frame_equal(saved, data, check_dtype=False)
    assert (OUTPUT / f'{prefix}_variance.csv').exists()
assert bc_cm.shape == (2, 2) and bc_cm.sum() == len(bc_parts['y_test'])
print('PASS: chia tập, scaler/PCA, validation, final test và bảng CSV.')
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--advisory", action="store_true", help="Báo thiếu mà không làm fail CI của repo khung")
    parser.add_argument("--kernel", help="Tên kernel cụ thể; mặc định dùng Python đang chạy script")
    args = parser.parse_args()
    nb = nbformat.read(ROOT / "Lab02_PCA.ipynb", as_version=4)
    nbformat.validate(nb)
    missing = []
    by_id = {cell.get("id"): cell for cell in nb.cells}
    required_ids = {"identity", "reflect-a1", "reflect-a2", "reflect-a3", "reflect-a4",
                    "reflect-a5-selection", "reflect-a5-test", "reflect-b1", "reflect-b2",
                    "reflect-b3-selection", "reflect-b3-test", "reflect-c"}
    missing.extend(sorted(required_ids - set(by_id)))
    identity = by_id.get("identity", {}).get("source", "")
    name = re.search(r"\*\*Họ tên:\*\*\s*([^\n]+)", identity)
    if not name or not name.group(1).strip() or "[ĐIỀN" in name.group(1):
        missing.append("họ tên")
    if not re.search(r"\*\*MSSV:\*\*\s*\d{10}(?:\s|$)", identity):
        missing.append("MSSV 10 chữ số")
    for cell in nb.cells:
        text = cell.source
        if "TODO[" in text or "[VIẾT NHẬN XÉT" in text or "[ĐIỀN " in text:
            missing.append(cell.get("id", "unknown"))
    if missing:
        status = "INCOMPLETE: còn phần bỏ trống: " + ", ".join(missing)
        print(status)
        if args.advisory:
            execute_notebook(kernel=args.kernel)
            print("::warning::Notebook còn TODO/thông tin/nhận xét. Chưa đủ điều kiện nộp.")
        exit_code = 0 if args.advisory else 1
    else:
        execute_notebook(kernel=args.kernel, extra_code=VERIFY_CODE)
        status = "PASS kỹ thuật; giảng viên vẫn cần chấm nội dung nhận xét."
        print(status)
        exit_code = 0
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write("## Tình trạng bài Lab 2\n\n" + status + "\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

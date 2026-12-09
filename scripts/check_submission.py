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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from src.lab_utils import CONFIGS, metric_values, model_dimensions

assert list(X_sp.columns) == FEATURES and 'Exam_Score' not in X_sp.columns
pd.testing.assert_series_equal(y_sp, df_sp['Exam_Score'])
assert X_bc.shape == (569, 30)
assert y_bc.value_counts().to_dict() == {0: 357, 1: 212}
assert configs_bc == CONFIGS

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
    # Đảo dấu toàn trục là hợp lệ; hệ số và tọa độ phải nhất quán với PCA đã fit.
    np.testing.assert_allclose(abs(pca.components_), abs(expected_pca.components_), atol=1e-9)
    np.testing.assert_allclose(keep2, pca.explained_variance_ratio_[:2].sum())
    assert n95 == int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), .95) + 1)
    np.testing.assert_allclose(coords, pca.transform(Z)[:, :2])
np.testing.assert_allclose(Z_val_sp, scaler_sp.transform(sp_parts['X_val']))
np.testing.assert_allclose(Z_test_sp, scaler_sp.transform(sp_parts['X_test']))
np.testing.assert_allclose(weights_sp.to_numpy(), pca_sp.components_[:2].T)
assert list(weights_sp.index) == FEATURES
assert list(weights_sp.columns) == ['PC1', 'PC2']
expected_summary = pd.DataFrame({
    'Config': ['Original', 'PCA-2', 'PCA-95'],
    'n_components': [len(FEATURES), 2, sp_n95],
    'retained_variance': [1., sp_keep2, np.cumsum(pca_sp.explained_variance_ratio_)[sp_n95 - 1]],
})
expected_summary['dimension_reduction'] = 1 - expected_summary['n_components'] / len(FEATURES)
pd.testing.assert_frame_equal(sp_summary, expected_summary, check_dtype=False)
for filename, data in [
    ('student_performance_summary.csv', sp_summary),
    ('student_performance_variance.csv', variance_table(pca_sp)),
    ('student_performance_components.csv', weights_sp.rename_axis('feature').reset_index()),
]:
    pd.testing.assert_frame_equal(pd.read_csv(OUTPUT / filename), data, check_dtype=False)

assert list(bc_val['Config']) == list(CONFIGS)
assert selected_bc == choose_config(bc_val), 'Phải chọn bằng validation'
for _, row in bc_val.iterrows():
    model = bc_models[row['Config']]
    np.testing.assert_allclose(model.named_steps['scale'].mean_, bc_parts['X_train'].mean(axis=0))
    assert int(model.named_steps['scale'].n_samples_seen_) == len(bc_parts['X_train'])
    classifier = model.named_steps['model']
    assert isinstance(classifier, LogisticRegression), 'Dùng Logistic Regression đã học'
    params = classifier.get_params()
    assert params['C'] == 1.0 and params['penalty'] == 'l2'
    assert params['solver'] == 'lbfgs' and params['max_iter'] == 3000
    assert params['class_weight'] is None and params['random_state'] == SEED
    setting = CONFIGS[row['Config']]
    assert ('pca' in model.named_steps) == (setting is not None)
    if setting is not None:
        assert model.named_steps['pca'].n_components == setting
        assert model.named_steps['pca'].n_samples_ == len(bc_parts['X_train'])
    assert row['n_components'] == model_dimensions(model)
    for metric, value in metric_values(bc_parts['y_val'], model.predict(bc_parts['X_val'])).items():
        np.testing.assert_allclose(row[metric], value)
assert list(bc_test['Role']) == ['Baseline', 'Selected']
assert list(bc_test['Config']) == ['Baseline', selected_bc]
X_dev = pd.concat([bc_parts['X_train'], bc_parts['X_val']])
for _, row in bc_test.iterrows():
    role = row['Role']
    final = bc_final_models[role]
    assert isinstance(final.named_steps['model'], LogisticRegression)
    assert int(final.named_steps['scale'].n_samples_seen_) == len(X_dev)
    np.testing.assert_allclose(final.named_steps['scale'].mean_, X_dev.mean(axis=0))
    np.testing.assert_array_equal(bc_predictions[role], final.predict(bc_parts['X_test']))
    assert row['n_components'] == model_dimensions(final)
    for metric, value in metric_values(bc_parts['y_test'], bc_predictions[role]).items():
        np.testing.assert_allclose(row[metric], value)
for filename, data in [
    ('breast_cancer_validation.csv', bc_val), ('breast_cancer_test.csv', bc_test),
    ('breast_cancer_variance.csv', variance_table(pca_bc)),
]:
    pd.testing.assert_frame_equal(pd.read_csv(OUTPUT / filename), data, check_dtype=False)
selection = json.loads((OUTPUT / 'selection_bc.json').read_text(encoding='utf-8'))
assert selection == {'selected': selected_bc, 'rule': 'maximum validation recall, then F1', 'seed': SEED}
np.testing.assert_array_equal(bc_cm, confusion_matrix(bc_parts['y_test'], bc_predictions['Selected'], labels=[0, 1]))
print('PASS: PCA, mức giảm chiều, Logistic Regression, validation/test, 6 CSV và 1 JSON.')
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
                    "reflect-a5", "reflect-b1", "reflect-b2",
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

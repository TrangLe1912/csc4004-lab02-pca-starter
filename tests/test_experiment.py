"""Kiểm tra hợp đồng thực nghiệm và chống nhầm nhãn/rò rỉ dữ liệu."""
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lab_utils import (
    CONFIGS, FEATURES, choose_config, compare_candidates, evaluate_final,
    load_student_data, load_cancer_data, make_model, split_data,
)


class ExperimentTests(unittest.TestCase):
    def test_data_contract_and_target_mapping(self):
        df, X, y = load_student_data()
        self.assertEqual(df.shape, (6607, 20))
        self.assertEqual(list(X.columns), FEATURES)
        self.assertNotIn('Exam_Score', X.columns)
        self.assertEqual(y.name, 'Exam_Score')
        Xc, yc = load_cancer_data()
        self.assertEqual(Xc.shape, (569, 30))
        self.assertEqual(yc.value_counts().to_dict(), {0: 357, 1: 212})

    def test_split_disjoint_reproducible_and_stratified(self):
        X, y = load_cancer_data()
        a = split_data(X, y, classification=True)
        b = split_data(X, y, classification=True)
        sets = [set(a['X_' + k].index) for k in ['train', 'val', 'test']]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(set.union(*sets), set(X.index))
        for k in ['train', 'val', 'test']:
            pd.testing.assert_frame_equal(a['X_' + k], b['X_' + k])
            self.assertLess(abs(a['y_' + k].mean() - y.mean()), 0.02)

    def test_validation_does_not_change_scaler_or_pca(self):
        # Validation cố tình lệch rất xa: nếu fit gộp sẽ đổi rõ mean/PCA.
        rng = np.random.RandomState(7)
        X = pd.DataFrame(rng.normal(size=(30, 3)), columns=list('abc'))
        y = pd.Series(rng.normal(size=30))
        _, models = compare_candidates(X, y, X + 1000, y, 'regression', CONFIGS)
        for model in models.values():
            np.testing.assert_allclose(model.named_steps['scale'].mean_, X.mean())
            self.assertEqual(model.named_steps['scale'].n_samples_seen_, len(X))
            if 'pca' in model.named_steps:
                self.assertEqual(model.named_steps['pca'].n_samples_, len(X))

    def test_selection_rules_and_ties(self):
        table = pd.DataFrame({'Config': list(CONFIGS), 'MAE': [2, 1, 1],
                              'Recall_malignant': [.8, .9, .9],
                              'F1_malignant': [.9, .8, .85]})
        self.assertEqual(choose_config(table, 'regression'), 'PCA-2')
        self.assertEqual(choose_config(table, 'classification'), 'PCA-95')
        table['MAE'] = 1
        self.assertEqual(choose_config(table, 'regression'), 'Baseline')

    def test_final_refit_uses_dev_preserves_train_models(self):
        X, y = load_cancer_data()
        parts = split_data(X, y, classification=True)
        val, models = compare_candidates(parts['X_train'], parts['y_train'],
                                          parts['X_val'], parts['y_val'], 'classification', CONFIGS)
        before = models['Baseline'].named_steps['scale'].mean_.copy()
        selected = choose_config(val, 'classification')
        table, fitted, preds = evaluate_final(parts, models, selected, 'classification')
        dev = pd.concat([parts['X_train'], parts['X_val']])
        np.testing.assert_array_equal(models['Baseline'].named_steps['scale'].mean_, before)
        for model in fitted.values():
            np.testing.assert_allclose(model.named_steps['scale'].mean_, dev.mean())
            self.assertEqual(model.named_steps['scale'].n_samples_seen_, len(dev))
        self.assertEqual(list(table['Role']), ['Baseline', 'Selected'])
        self.assertEqual(len(preds['Selected']), len(parts['X_test']))

    def test_full_pca_preserves_knn_distances(self):
        # Dữ liệu liên tục tránh hòa khoảng cách; giữ toàn bộ PC là phép quay.
        rng = np.random.RandomState(12)
        X = pd.DataFrame(rng.normal(size=(60, 6)))
        y = pd.Series(rng.normal(size=60))
        Xt = pd.DataFrame(rng.normal(size=(10, 6)))
        baseline = make_model('regression').fit(X, y)
        rotated = make_model('regression', 6).fit(X, y)
        np.testing.assert_allclose(baseline.predict(Xt), rotated.predict(Xt), atol=1e-12)


if __name__ == '__main__':
    unittest.main()

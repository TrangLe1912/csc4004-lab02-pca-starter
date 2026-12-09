"""Kiểm tra dữ liệu, Logistic Regression và tính độc lập của các tập."""
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lab_utils import (
    CONFIGS, FEATURES, choose_config, compare_candidates, evaluate_final,
    load_student_data, load_cancer_data, make_model, split_data,
)


class ExperimentTests(unittest.TestCase):
    def test_data_contract_and_label_mapping(self):
        df, X, colors = load_student_data()
        self.assertEqual(df.shape, (6607, 20))
        self.assertEqual(list(X.columns), FEATURES)
        self.assertNotIn('Exam_Score', X.columns)
        self.assertEqual(colors.name, 'Exam_Score')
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

    def test_same_logit_parameters_across_pca_configurations(self):
        parameters = []
        for components in CONFIGS.values():
            pipeline = make_model(components)
            self.assertIsInstance(pipeline.named_steps['model'], LogisticRegression)
            parameters.append(pipeline.named_steps['model'].get_params())
        self.assertTrue(all(params == parameters[0] for params in parameters))
        self.assertEqual(parameters[0]['C'], 1.0)
        self.assertEqual(parameters[0]['solver'], 'lbfgs')
        self.assertEqual(parameters[0]['max_iter'], 3000)

    def test_validation_does_not_change_scaler_or_pca(self):
        rng = np.random.RandomState(7)
        X = pd.DataFrame(rng.normal(size=(30, 3)), columns=list('abc'))
        y = pd.Series([0, 1] * 15)
        _, models = compare_candidates(X, y, X + 1000, y, CONFIGS)
        for model in models.values():
            np.testing.assert_allclose(model.named_steps['scale'].mean_, X.mean())
            self.assertEqual(model.named_steps['scale'].n_samples_seen_, len(X))
            if 'pca' in model.named_steps:
                self.assertEqual(model.named_steps['pca'].n_samples_, len(X))

    def test_selection_uses_recall_then_f1_and_stable_ties(self):
        table = pd.DataFrame({'Config': list(CONFIGS),
                              'Recall_malignant': [.8, .9, .9],
                              'F1_malignant': [.9, .8, .85]})
        self.assertEqual(choose_config(table), 'PCA-95')
        table['Recall_malignant'] = 1
        table['F1_malignant'] = 1
        self.assertEqual(choose_config(table), 'Baseline')

    def test_final_refit_uses_dev_preserves_train_models(self):
        X, y = load_cancer_data()
        parts = split_data(X, y, classification=True)
        _, models = compare_candidates(parts['X_train'], parts['y_train'],
                                        parts['X_val'], parts['y_val'], CONFIGS)
        before = models['Baseline'].named_steps['scale'].mean_.copy()
        # Chọn PCA-95 để kiểm tra cả bước PCA sau khi fit lại.
        table, fitted, preds = evaluate_final(parts, models, 'PCA-95')
        dev = pd.concat([parts['X_train'], parts['X_val']])
        np.testing.assert_array_equal(models['Baseline'].named_steps['scale'].mean_, before)
        for model in fitted.values():
            np.testing.assert_allclose(model.named_steps['scale'].mean_, dev.mean())
            self.assertEqual(model.named_steps['scale'].n_samples_seen_, len(dev))
            self.assertIsInstance(model.named_steps['model'], LogisticRegression)
        self.assertEqual(fitted['Selected'].named_steps['pca'].n_samples_, len(dev))
        self.assertEqual(list(table['Role']), ['Baseline', 'Selected'])
        self.assertEqual(len(preds['Selected']), len(parts['X_test']))

    def test_student_pca95_can_keep_all_six_dimensions(self):
        _, X, colors = load_student_data()
        parts = split_data(X, colors)
        Z = StandardScaler().fit_transform(parts['X_train'])
        pca = PCA(svd_solver='full').fit(Z)
        n95 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), .95) + 1)
        self.assertEqual(n95, len(FEATURES))
        self.assertLess(pca.explained_variance_ratio_[:2].sum(), .95)


if __name__ == '__main__':
    unittest.main()

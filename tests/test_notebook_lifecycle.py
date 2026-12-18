import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class NotebookLifecycleTests(unittest.TestCase):
    def test_all_algorithm_notebooks_include_full_ml_lifecycle(self):
        required = [
            "Problem Definition", "Data Collection", "Data Integration",
            "Data Understanding", "Exploratory Data Analysis (EDA)",
            "Data Quality Assessment", "Data Cleaning", "Data Preprocessing",
            "Data Splitting", "Feature Engineering", "Feature Extraction",
            "Feature Selection", "Dimensionality Reduction",
            "Handling Imbalanced Data", "Baseline Modeling", "Model Selection",
            "Model Training", "Cross-Validation", "Hyperparameter Optimization",
            "Model Evaluation", "Model Validation & Robustness",
            "Model Saving & Serialization", "Model Deployment", "Model Monitoring",
        ]
        for path in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            markdown = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "markdown"
            )
            for phase in required:
                self.assertIn(phase, markdown, f"{path.name} missing {phase}")

    def test_notebooks_have_executable_quality_eda_and_baseline_cells(self):
        for path in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "code"
            )
            self.assertIn("Data quality audit:", code, path.name)
            self.assertIn("Compact EDA:", code, path.name)
            self.assertTrue(
                "baseline_model =" in code or "baseline_kmeans =" in code,
                f"{path.name} has no executable baseline",
            )

    def test_logistic_regression_notebook_has_distinct_variants_and_dashboard_bundle(self):
        path = ROOT / "notebooks" / "02_Logistic_Regression.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for variant in [
            "Logistic Regression — LBFGS / L2",
            "Logistic Regression — SAGA / Elastic Net",
            "Logistic Regression — Liblinear / L2",
            "SGD Logistic Classifier — Log Loss",
        ]:
            self.assertIn(variant, code)
        for capability in [
            "ForestFeatureEngineer()",
            "VarianceThreshold()",
            "class_weight",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "logistic_regression_cv_trials.csv",
            "logistic_regression_variants.csv",
            "logistic_regression.joblib",
            '"feature_names": list(X_train.columns)',
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)

    def test_notebooks_are_clean_and_do_not_reinstall_dependencies(self):
        for path in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                self.assertTrue("".join(cell.get("source", [])).strip(), path.name)
                if cell["cell_type"] == "code":
                    self.assertNotIn("%pip", "".join(cell.get("source", [])), path.name)
                    self.assertIsNone(cell.get("execution_count"), path.name)
                    self.assertEqual(cell.get("outputs", []), [], path.name)

    def test_svm_notebook_has_distinct_families_feature_pipeline_and_serialization(self):
        path = ROOT / "notebooks" / "03_SVM.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for variant in [
            "LinearSVC / Squared Hinge",
            "SGDClassifier / Hinge",
            "SVC / Linear Kernel",
            "SVC / RBF Kernel",
            "Nystroem RBF + LinearSVC",
        ]:
            self.assertIn(variant, code)
        for capability in [
            "ForestFeatureEngineer()",
            "StandardScaler()",
            "SelectKBest(score_func=f_classif, k=40)",
            "PCA(n_components=0.95",
            "class_weight",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "svm_cv_trials.csv",
            "svm_variants.csv",
            "svm.joblib",
            "roc_auc_ovr_macro",
            "average_precision_macro",
            '"feature_names": list(X_train.columns)',
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)
        self.assertEqual(len(notebook["cells"]), 18)
        self.assertTrue(all(
            cell.get("execution_count") is None and cell.get("outputs", []) == []
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_knn_notebook_compares_neighbor_families_and_serializes_pipeline(self):
        path = ROOT / "notebooks" / "04_KNN.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for variant in [
            "KNeighbors — Brute Force",
            "KNeighbors — KD Tree",
            "KNeighbors — Ball Tree",
            "RadiusNeighbors — Brute Force",
        ]:
            self.assertIn(variant, code)
        for capability in [
            "ForestFeatureEngineer()",
            "StandardScaler()",
            "SelectKBest(score_func=f_classif, k=30)",
            "PCA(n_components=0.95",
            "model__n_neighbors",
            "model__weights",
            "model__p",
            "model__radius",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "knn_cv_trials.csv",
            "knn_variants.csv",
            "knn.joblib",
            "prediction_ms_per_row",
            "artifact_size_mb",
            '"feature_names": list(X_train.columns)',
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)
        self.assertEqual(len(notebook["cells"]), 18)
        self.assertTrue(all(
            cell.get("execution_count") is None and cell.get("outputs", []) == []
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_naive_bayes_notebook_compares_likelihood_families_and_serializes(self):
        path = ROOT / "notebooks" / "05_Naive_Bayes.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for variant in [
            "Gaussian Naive Bayes",
            "Multinomial Naive Bayes",
            "Complement Naive Bayes",
            "Bernoulli Naive Bayes",
            "Categorical Naive Bayes",
        ]:
            self.assertIn(variant, code)
        for capability in [
            "ForestFeatureEngineer()",
            "StandardScaler()",
            "MinMaxScaler()",
            "KBinsDiscretizer(",
            "model__var_smoothing",
            "model__alpha",
            "model__fit_prior",
            "model__norm",
            "model__binarize",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "naive_bayes_cv_trials.csv",
            "naive_bayes_variants.csv",
            "naive_bayes.joblib",
            "roc_auc_ovr_macro",
            "average_precision_macro",
            '"feature_names": list(X_train.columns)',
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)
        self.assertEqual(len(notebook["cells"]), 18)
        self.assertTrue(all(
            cell.get("execution_count") is None and cell.get("outputs", []) == []
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_decision_tree_notebook_compares_tree_families_and_serializes(self):
        path = ROOT / "notebooks" / "06_Decision_Tree.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for variant in [
            "CART Decision Tree",
            "Extremely Randomized Tree",
        ]:
            self.assertIn(variant, code)
        for capability in [
            "ForestFeatureEngineer()",
            "SelectKBest(score_func=f_classif, k=30)",
            "PCA(n_components=0.95",
            "model__criterion",
            "model__max_depth",
            "model__min_samples_split",
            "model__min_samples_leaf",
            "model__class_weight",
            "model__ccp_alpha",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "decision_tree_cv_trials.csv",
            "decision_tree_variants.csv",
            "decision_tree.joblib",
            "tree_depth",
            "tree_leaf_count",
            "roc_auc_ovr_macro",
            "average_precision_macro",
            '"feature_names": list(X_train.columns)',
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)
        self.assertEqual(len(notebook["cells"]), 18)
        self.assertTrue(all(
            cell.get("execution_count") is None and cell.get("outputs", []) == []
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_kmeans_notebook_compares_unsupervised_families_and_dashboard_bundle(self):
        path = ROOT / "notebooks" / "07_KMeans.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for family in ["KMeans", "MiniBatchKMeans", "BisectingKMeans"]:
            self.assertIn(family, code)
        for capability in [
            "ForestFeatureEngineer()",
            "VarianceThreshold(",
            "StandardScaler()",
            "RobustScaler(",
            "PCA(n_components=0.95",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "KFold(n_splits=CV_SPLITS",
            "ParameterSampler(",
            "get_params(deep=False)",
            "model__n_clusters",
            "model__n_init",
            "model__batch_size",
            "model__bisecting_strategy",
            "silhouette_score(",
            "davies_bouldin_score(",
            "calinski_harabasz_score(",
            "adjusted_rand_score(",
            "normalized_mutual_info_score(",
            "kmeans_cv_trials.csv",
            "kmeans_variants.csv",
            "kmeans_baseline_metrics.csv",
            "kmeans_test_cluster_sizes.csv",
            "kmeans_bundle.joblib",
            '"scaler": preprocessor',
            '"model": cluster_estimator',
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)
        self.assertTrue(any(
            token in code for token in ("baseline_kmeans =", "baseline_model =")
        ))
        self.assertEqual(len(notebook["cells"]), 17)
        self.assertTrue(all(
            cell.get("execution_count") is None and cell.get("outputs", []) == []
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

if __name__ == "__main__":
    unittest.main()

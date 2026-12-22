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
        for path in sorted((ROOT / "notebooks").glob("0[2-8]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            markdown = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "markdown"
            )
            for phase in required:
                self.assertIn(phase, markdown, f"{path.name} missing {phase}")

    def test_notebooks_have_executable_quality_eda_and_baseline_cells(self):
        for path in sorted((ROOT / "notebooks").glob("0[2-8]_*.ipynb")):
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
        path = ROOT / "notebooks" / "03_Logistic_Regression.ipynb"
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

    def test_notebooks_have_saved_outputs_and_do_not_reinstall_dependencies(self):
        for path in sorted((ROOT / "notebooks").glob("0[2-8]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
            for cell in notebook["cells"]:
                self.assertTrue("".join(cell.get("source", [])).strip(), path.name)
                if cell["cell_type"] == "code":
                    self.assertNotIn("%pip", "".join(cell.get("source", [])), path.name)
                    self.assertIsNotNone(cell.get("execution_count"), path.name)
                    self.assertFalse(any(
                        output.get("output_type") == "error"
                        for output in cell.get("outputs", [])
                    ), path.name)
            self.assertGreater(
                sum(len(cell.get("outputs", [])) for cell in code_cells), 0, path.name
            )

    def test_svm_notebook_has_distinct_families_feature_pipeline_and_serialization(self):
        path = ROOT / "notebooks" / "04_SVM.ipynb"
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
            "NumericScaler()",
            "SCALER_OPTIONS",
            "SelectKBest(score_func=f_classif, k=40)",
            "PCA(n_components=0.95",
            "class_weight",
            "X_calibration",
            "y_calibration",
            "eda_train_frame = df.loc[X_train.index]",
            "decision_function(X_calibration)",
            "svm_effect_scaling.csv",
            "calibration_split_is_independent",
            "FORESTIQ_NOTEBOOK_SMOKE_ITERATIONS",
            "svm_cv_trials.csv",
            "svm_variants.csv",
            "svm.joblib",
            "roc_auc_ovr_macro",
            "average_precision_macro",
            '"feature_names": list(X_train.columns)',
            "np.testing.assert_array_equal",
            # completeness additions embedded directly in the SVM source notebook
            "svm_calibration.csv",
            "svm_selective_prediction.csv",
            "svm_model_card.json",
            "svm_complexity.csv",
            "svm_reference_scores.csv",
            "deployed_predict_with_confidence",
            '"tuning_seconds": float(',
            "model_bundle[\"calibrator\"]",
        ]:
            self.assertIn(capability, code)
        # the baseline/reference CSV must NOT end in _metrics.csv, or notebook 09 would list it as an algorithm
        self.assertNotIn("svm_baseline_metrics.csv", code)
        self.assertEqual(len(notebook["cells"]), 55)
        self.assertTrue(all(
            cell.get("execution_count") is not None and not any(output.get("output_type") == "error" for output in cell.get("outputs", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_knn_notebook_compares_neighbor_families_and_serializes_pipeline(self):
        path = ROOT / "notebooks" / "05_KNN.ipynb"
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
            "MinMaxScaler()",
            "RobustScaler()",
            "SCALER_OPTIONS",
            "knn_baseline_reference.csv",
            "knn_model_card.json",
            "knn_selective_prediction.csv",
            "knn_effect_scaling.csv",
            "knn_complexity.csv",
            "knn_monitoring_baseline.json",
            "knn_noise_robustness.csv",
            "knn_feature_drift.csv",
            "deployed_predict(frame)",
            "np.testing.assert_array_equal",
        ]:
            self.assertIn(capability, code)
        self.assertNotIn("knn_baseline_metrics.csv", code)
        self.assertIn("no KNN class_weight", code)
        self.assertEqual(code.count("target_labels_are_1_to_7"), 1)
        self.assertEqual(code.count('"heldout_macro_f1"'), 1)
        self.assertEqual(code.count("SCALER_OPTIONS ="), 1)
        self.assertEqual(len(notebook["cells"]), 35)
        self.assertTrue(all(
            cell.get("execution_count") is not None and not any(output.get("output_type") == "error" for output in cell.get("outputs", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_naive_bayes_notebook_compares_likelihood_families_and_serializes(self):
        path = ROOT / "notebooks" / "06_Naive_Bayes.ipynb"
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
            "SELECTOR_K_VALUES",
            "model__priors",
            "log_loss_multiclass",
            "brier_score_multiclass",
            "top_label_ece",
            "naive_bayes_calibration.csv",
            "naive_bayes_selective_prediction.csv",
            "naive_bayes_baseline_reference.csv",
            "naive_bayes_model_card.json",
            "naive_bayes_data_quality_report.csv",
            "deployed_predict_proba",
            "duplicate column names",
            "numeric_prediction_drift",
            "naive_bayes_monitoring_baseline.json",
            "np.testing.assert_allclose",
            '"run_mode": "smoke" if FAST_DEMO else "full"',
        ]:
            self.assertIn(capability, code)
        self.assertNotIn("naive_bayes_baseline_metrics.csv", code)
        self.assertIn("no class_weight", code)
        self.assertEqual(len(notebook["cells"]), 35)
        self.assertTrue(all(
            cell.get("execution_count") is not None and not any(output.get("output_type") == "error" for output in cell.get("outputs", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_decision_tree_notebook_compares_tree_families_and_serializes(self):
        path = ROOT / "notebooks" / "07_Decision_Tree.ipynb"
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
            "SELECTOR_OPTIONS",
            "model__max_leaf_nodes",
            "model__min_impurity_decrease",
            "log_loss_multiclass",
            "brier_score_multiclass",
            "top_label_ece",
            "decision_tree_calibration.csv",
            "decision_tree_selective_prediction.csv",
            "decision_tree_baseline_reference.csv",
            "decision_tree_model_card.json",
            "decision_tree_data_quality_report.csv",
            "decision_tree_complexity.csv",
            "deployed_predict_proba",
            "duplicate column names",
            "numeric_prediction_drift",
            "decision_tree_monitoring_baseline.json",
            "np.testing.assert_allclose",
            '"run_mode": "smoke" if FAST_DEMO else "full"',
        ]:
            self.assertIn(capability, code)
        self.assertNotIn("decision_tree_baseline_metrics.csv", code)
        self.assertEqual(len(notebook["cells"]), 35)
        self.assertTrue(all(
            cell.get("execution_count") is not None and not any(output.get("output_type") == "error" for output in cell.get("outputs", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_kmeans_notebook_compares_unsupervised_families_and_dashboard_bundle(self):
        path = ROOT / "notebooks" / "08_KMeans.ipynb"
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
            "kmeans_baseline_reference.csv",
            "kmeans_test_cluster_sizes.csv",
            "kmeans_bundle.joblib",
            '"scaler": preprocessor',
            '"model": cluster_estimator',
            "np.testing.assert_array_equal",
            "silhouette_samples(",
            "silhouette_ci_95_low",
            "silhouette_delta_vs_baseline_test",
            "kmeans_silhouette_confidence_interval.csv",
            "kmeans_model_card.json",
            '"bundle_version": 2',
            "duplicate column names",
            "kmeans_cluster_drift.csv",
            "clusters_absent_from_test",
        ]:
            self.assertIn(capability, code)
        self.assertTrue(any(
            token in code for token in ("baseline_kmeans =", "baseline_model =")
        ))
        self.assertEqual(len(notebook["cells"]), 33)
        self.assertTrue(all(
            cell.get("execution_count") is not None and not any(output.get("output_type") == "error" for output in cell.get("outputs", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ))

    def test_kmeans_notebook_is_self_contained_and_uses_canonical_dataset(self):
        path = ROOT / "notebooks" / "08_KMeans.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\n".join("".join(c.get("source", [])) for c in notebook["cells"] if c["cell_type"] == "code")
        self.assertIn("covertype_preprocessed.parquet", code)
        self.assertNotIn("fetch_covtype(", code)
        self.assertFalse((ROOT / "improve_kmeans_notebook.py").exists())
        self.assertFalse((ROOT / "finalize_kmeans_notebook.py").exists())



class NotebookAuditImprovementTests(unittest.TestCase):
    def test_colab_runner_accepts_saved_outputs_and_clears_them_before_execution(self):
        notebook = json.loads((ROOT / "notebooks" / "00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for token in [
            "notebook_code_sha256",
            "saved_output_count",
            "ClearOutputPreprocessor.enabled=True",
            "expected_code_sha256",
            "executed_code_cells",
        ]:
            self.assertIn(token, source)

    def test_classification_row_fingerprints_are_order_independent(self):
        for number in range(3, 8):
            path = next((ROOT / "notebooks").glob(f"{number:02d}_*.ipynb"))
            notebook = json.loads(path.read_text(encoding="utf-8"))
            source = "\\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "code"
            )
            self.assertIn('sorted(X_test.index.tolist())', source, path.name)

    def test_paired_comparison_uses_stratified_bootstrap_holm_and_metric_fingerprints(self):
        notebook = json.loads((ROOT / "notebooks" / "09_Model_Comparison.ipynb").read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        for token in [
            "class_positions",
            "Stratified paired bootstrap",
            "metric_sources",
            "canonical_test_row_id_sha256",
            "mcnemar_holm_adjusted_p_value",
            "mcnemar_significant_holm_0_05",
            "holm_order",
            "run_mode_known and not smoke_row",
        ]:
            self.assertIn(token, source)

    def test_regression_and_logistic_serving_inputs_are_strictly_validated(self):
        for name in ["02_Linear_Regression.ipynb", "03_Logistic_Regression.ipynb"]:
            notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
            source = "\\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "code"
            )
            for token in [
                "isinstance(frame, pd.DataFrame)",
                "if frame.empty:",
                "if not frame.columns.is_unique:",
                'ordered = ordered.apply(pd.to_numeric, errors=',
                "np.isfinite(ordered.to_numpy(dtype=float)).all()",
                "duplicate columns",
                "non-numeric values",
                "non-finite values",
                "empty batch",
                "Non-DataFrame validation works",
            ]:
                self.assertIn(token, source, name)
        logistic = json.loads((ROOT / "notebooks" / "03_Logistic_Regression.ipynb").read_text(encoding="utf-8"))
        logistic_source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in logistic["cells"] if cell["cell_type"] == "code"
        )
        self.assertIn("low_confidence_threshold must be between 0 and 1", logistic_source)



if __name__ == "__main__":
    unittest.main()



class NotebookPipelineContractTests(unittest.TestCase):
    def test_preparation_notebook_covers_raw_to_processed_handoff(self):
        path = ROOT / "notebooks" / "01_Data_Preparation.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        markdown = "\n".join("".join(c.get("source", [])) for c in notebook["cells"] if c["cell_type"] == "markdown")
        code = "\n".join("".join(c.get("source", [])) for c in notebook["cells"] if c["cell_type"] == "code")
        for phrase in ["Problem Definition", "Data Collection", "Data Understanding",
                       "EDA for Raw Data", "Data Cleaning", "Data Preprocessing",
                       "EDA for Preprocessed Data", "Save the shared Preprocessed Data"]:
            self.assertIn(phrase, markdown)
        self.assertIn("fetch_covtype(as_frame=True", code)
        self.assertIn("covertype_preprocessed.parquet", code)
        self.assertIn("to_parquet(", code)
        self.assertIn("covertype_manifest.json", code)

    def test_all_algorithm_notebooks_load_the_same_preprocessed_dataset(self):
        for number in range(2, 9):
            paths = list((ROOT / "notebooks").glob(f"{number:02d}_*.ipynb"))
            self.assertEqual(len(paths), 1)
            notebook = json.loads(paths[0].read_text(encoding="utf-8"))
            code = "\n".join("".join(c.get("source", [])) for c in notebook["cells"] if c["cell_type"] == "code")
            self.assertIn("covertype_preprocessed.parquet", code, paths[0].name)
            self.assertNotIn("fetch_covtype(", code, paths[0].name)

    def test_colab_master_runs_pipeline_in_dependency_order(self):
        path = ROOT / "notebooks" / "00_Run_All_Notebooks_Colab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\n".join("".join(c.get("source", [])) for c in notebook["cells"] if c["cell_type"] == "code")
        ordered = ["01_Data_Preparation.ipynb", "02_Linear_Regression.ipynb",
                   "03_Logistic_Regression.ipynb", "04_SVM.ipynb", "05_KNN.ipynb",
                   "06_Naive_Bayes.ipynb", "07_Decision_Tree.ipynb",
                   "08_KMeans.ipynb", "09_Model_Comparison.ipynb"]
        positions = [code.index(name) for name in ordered]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("nbconvert", code)
        self.assertIn("FORESTIQ_NOTEBOOK_SMOKE", code)


class NotebookLifecycleStageSectionTests(unittest.TestCase):
    STAGES = [
        "EDA", "Data Preprocessing", "Data Splitting", "Feature Engineering",
        "Feature Extraction", "Feature Selection", "Dimensionality Reduction",
        "Handling Imbalanced Data", "Baseline Modeling", "Model Selection",
        "Model Training", "Cross-Validation", "Hyperparameter Optimization",
        "Model Evaluation", "Model Validation & Robustness",
        "Model Saving & Serialization", "Model Deployment", "Model Monitoring",
    ]

    def test_every_algorithm_notebook_has_a_section_for_each_of_the_18_stages(self):
        for path in sorted((ROOT / "notebooks").glob("0[2-8]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            headings = "\n".join(
                line for cell in notebook["cells"] if cell["cell_type"] == "markdown"
                for line in "".join(cell.get("source", [])).splitlines()
                if line.startswith("## Lifecycle Stage")
            )
            for stage in self.STAGES:
                self.assertIn(stage, headings, f"{path.name} has no section for {stage}")

    def test_deployment_and_monitoring_stages_are_executable(self):
        for path in sorted((ROOT / "notebooks").glob("0[2-8]_*.ipynb")):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code = "\n".join(
                "".join(c.get("source", [])) for c in notebook["cells"] if c["cell_type"] == "code"
            )
            self.assertIn("feature_drift_report(", code, path.name)
            self.assertIn("_monitoring_baseline.json", code, path.name)
            self.assertIn("_noise_robustness.csv", code, path.name)
            self.assertTrue("def deployed_predict" in code or "def deployed_assign_cluster" in code, path.name)

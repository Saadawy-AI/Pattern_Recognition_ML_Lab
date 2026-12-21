import ast
import json
import unittest
from pathlib import Path

import nbformat

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOKS=ROOT/"notebooks"
class ProjectStructureTests(unittest.TestCase):
    def test_all_canonical_notebooks_pass_nbformat_schema_validation(self):
        for path in sorted(NOTEBOOKS.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)

    def test_all_notebooks_are_valid_json(self):
        files=sorted(NOTEBOOKS.glob("*.ipynb"))
        self.assertEqual(len(files),10)
        for path in files:
            nb=json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"],4)
            self.assertGreater(len(nb["cells"]),0)

    def test_all_notebook_cells_have_unique_ids(self):
        for path in NOTEBOOKS.glob("*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            cell_ids = [cell.get("id") for cell in notebook["cells"]]
            self.assertTrue(all(isinstance(value, str) and value for value in cell_ids), path.name)
            self.assertEqual(len(cell_ids), len(set(cell_ids)), path.name)

    def test_canonical_notebook_sequence_exists(self):
        expected=["00_Run_All_Notebooks_Colab.ipynb","01_Data_Preparation.ipynb",
          "02_Linear_Regression.ipynb","03_Logistic_Regression.ipynb","04_SVM.ipynb",
          "05_KNN.ipynb","06_Naive_Bayes.ipynb","07_Decision_Tree.ipynb",
          "08_KMeans.ipynb","09_Model_Comparison.ipynb"]
        actual={p.name for p in NOTEBOOKS.glob("*.ipynb")}
        self.assertEqual(actual,set(expected))

    def test_colab_master_exists_and_runs_all_notebooks_in_order(self):
        nb=json.loads((NOTEBOOKS/"00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source="\n".join("".join(c.get("source",[])) for c in nb["cells"])
        for cell_index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"00_Run_All_Notebooks_Colab.ipynb:cell-{cell_index}")
        ordered=["01_Data_Preparation.ipynb","02_Linear_Regression.ipynb","03_Logistic_Regression.ipynb",
          "04_SVM.ipynb","05_KNN.ipynb","06_Naive_Bayes.ipynb","07_Decision_Tree.ipynb",
          "08_KMeans.ipynb","09_Model_Comparison.ipynb"]
        positions=[source.index(name) for name in ordered]
        self.assertEqual(positions,sorted(positions))
        for token in ["nbconvert", "requirements-notebooks.txt", "NOTEBOOK_SEQUENCE",
          "verify_data_handoff", "verify_model_metrics", "verify_comparison_report",
          "run_manifest.json", "Pattern_Recognition_ML_Lab_Results_", "AUTO_DOWNLOAD_RESULTS",
          "NOTEBOOK_WALL_TIMEOUT_SECONDS", "The ten notebooks are the canonical source of truth",
          "does not generate or rewrite any notebook", "family_variant_path", "cv_trial_path"]:
            self.assertIn(token,source)
        self.assertFalse((ROOT/"generate_algorithm_notebooks.py").exists())
        self.assertFalse((ROOT/"restructure_notebooks.py").exists())


    def test_preparation_and_model_notebooks_share_parquet_contract(self):
        prep=json.loads((NOTEBOOKS/"01_Data_Preparation.ipynb").read_text(encoding="utf-8"))
        prep_source="\n".join("".join(c.get("source",[])) for c in prep["cells"])
        self.assertIn("fetch_covtype(as_frame=True",prep_source)
        self.assertIn("to_parquet(",prep_source)
        for number in range(2,9):
            path=next(NOTEBOOKS.glob(f"{number:02d}_*.ipynb"))
            nb=json.loads(path.read_text(encoding="utf-8"))
            source="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
            self.assertIn("covertype_preprocessed.parquet",source,path.name)
            self.assertNotIn("fetch_covtype(",source,path.name)

    def test_supervised_notebooks_use_five_fold_cv(self):
        names=["02_Linear_Regression.ipynb","03_Logistic_Regression.ipynb","04_SVM.ipynb",
          "05_KNN.ipynb","06_Naive_Bayes.ipynb","07_Decision_Tree.ipynb"]
        for name in names:
            nb=json.loads((NOTEBOOKS/name).read_text(encoding="utf-8"))
            source="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
            self.assertIn("CV_SPLITS = 2 if FAST_DEMO else 5",source)
            self.assertIn("cv_splits=CV_SPLITS",source)
            self.assertIn("run_supervised_variants",source)
            self.assertIn("_cv_trials.csv",source)
            self.assertIn("_variants.csv",source)

    def test_algorithm_notebooks_cover_multiple_estimator_families(self):
        names=["02_Linear_Regression.ipynb","03_Logistic_Regression.ipynb","04_SVM.ipynb",
          "05_KNN.ipynb","06_Naive_Bayes.ipynb","07_Decision_Tree.ipynb"]
        for name in names:
            nb=json.loads((NOTEBOOKS/name).read_text(encoding="utf-8"))
            source="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
            self.assertIn("specifications =",source,name)
            self.assertIn("run_supervised_variants",source,name)
            self.assertIn("classification_holdout_metrics" if name!="02_Linear_Regression.ipynb" else "regression_holdout_metrics",source,name)
        decision_tree=json.loads((NOTEBOOKS/"07_Decision_Tree.ipynb").read_text(encoding="utf-8"))
        decision_source="\n".join("".join(c.get("source",[])) for c in decision_tree["cells"] if c["cell_type"]=="code")
        self.assertIn("RandomForestClassifier",decision_source)
        self.assertIn("Random Forest — Bagged Trees",decision_source)
        self.assertIn("HistGradientBoostingClassifier",decision_source)
        self.assertIn("Histogram Gradient Boosting",decision_source)
        kmeans=json.loads((NOTEBOOKS/"08_KMeans.ipynb").read_text(encoding="utf-8"))
        source="\n".join("".join(c.get("source",[])) for c in kmeans["cells"] if c["cell_type"]=="code")
        for estimator in ["KMeans","MiniBatchKMeans","BisectingKMeans","ParameterSampler"]:
            self.assertIn(estimator,source)

    def test_all_algorithm_notebooks_tune_fold_local_feature_representations(self):
        supervised = [
            "02_Linear_Regression.ipynb", "03_Logistic_Regression.ipynb",
            "04_SVM.ipynb", "05_KNN.ipynb", "06_Naive_Bayes.ipynb",
            "07_Decision_Tree.ipynb",
        ]
        for name in supervised:
            notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
            source = "\\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell.get("cell_type") == "code"
            )
            self.assertIn("feature_engineering__feature_set", source, name)
            self.assertIn('"basic", "terrain", "landcover"', source, name)
        regression = json.loads((NOTEBOOKS / "02_Linear_Regression.ipynb").read_text(encoding="utf-8"))
        regression_source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in regression["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("RobustScaler()", regression_source)
        self.assertIn("MinMaxScaler()", regression_source)
        logistic = json.loads((NOTEBOOKS / "03_Logistic_Regression.ipynb").read_text(encoding="utf-8"))
        logistic_source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in logistic["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn('"scale": [StandardScaler(), RobustScaler()]', logistic_source)
        kmeans = json.loads((NOTEBOOKS / "08_KMeans.ipynb").read_text(encoding="utf-8"))
        kmeans_source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in kmeans["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("FeatureGroupScaler", kmeans_source)
        self.assertIn("scaler__scaler__soil_weight", kmeans_source)
        self.assertIn("scaler__scaler__wilderness_weight", kmeans_source)

    def test_decision_tree_search_has_bounded_full_run_budget(self):
        notebook = json.loads((NOTEBOOKS / "07_Decision_Tree.ipynb").read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertEqual(source.count('"n_iter": 4'), 4)
        self.assertIn("SAMPLE_ROWS = min(80_000, len(X_train))", source)
        self.assertIn("ENSEMBLE_SAMPLE_ROWS = min(45_000, len(X_train))", source)
        self.assertIn("early_stopping=True", source)
        self.assertIn("max_bins=127", source)
        self.assertIn('"model__max_iter": [80, 120, 160]', source)
        self.assertIn('"model__n_estimators": [60, 100, 120]', source)

        master = json.loads((NOTEBOOKS / "00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        master_source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in master["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("NOTEBOOK_CELL_TIMEOUT_SECONDS = 7200", master_source)

    def test_decision_tree_complexity_profile_supports_single_forest_and_boosted_trees(self):
        import numpy as np
        from sklearn.datasets import make_classification
        from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
        from sklearn.tree import DecisionTreeClassifier

        notebook = json.loads((NOTEBOOKS / "07_Decision_Tree.ipynb").read_text(encoding="utf-8"))
        source = next(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
            and "def tree_complexity_profile(estimator):" in "".join(cell.get("source", []))
        )
        module = ast.parse(source)
        helper_node = next(
            node for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "tree_complexity_profile"
        )
        namespace = {"np": np}
        exec(compile(ast.Module(body=[helper_node], type_ignores=[]), "tree_complexity_profile", "exec"), namespace)
        profile = namespace["tree_complexity_profile"]

        X, y = make_classification(
            n_samples=160, n_features=8, n_informative=5, n_redundant=0,
            n_classes=3, n_clusters_per_class=1, random_state=42,
        )
        estimators = [
            DecisionTreeClassifier(max_depth=4, random_state=42),
            RandomForestClassifier(n_estimators=5, max_depth=4, n_jobs=1, random_state=42),
            HistGradientBoostingClassifier(
                max_iter=4, max_leaf_nodes=7, max_depth=3,
                early_stopping=False, random_state=42,
            ),
        ]
        for estimator in estimators:
            estimator.fit(X, y)
            summary = profile(estimator)
            self.assertGreater(summary["estimator_count"], 0)
            self.assertGreaterEqual(summary["max_depth"], 0)
            self.assertGreaterEqual(summary["mean_depth"], 0)
            self.assertGreaterEqual(summary["total_leaf_nodes"], summary["estimator_count"])
            self.assertGreaterEqual(summary["total_nodes"], summary["total_leaf_nodes"])

    def test_model_comparison_aggregates_metrics_variants_and_trials(self):
        nb=json.loads((NOTEBOOKS/"09_Model_Comparison.ipynb").read_text(encoding="utf-8"))
        source="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
        for token in ['METRICS.glob("*_metrics.csv")','METRICS.glob("*_variants.csv")',
          'METRICS.glob("*_cv_trials.csv")','all_algorithms_metrics.csv',
          'all_algorithms_family_comparison.csv','all_algorithms_parameter_trials.csv']:
            self.assertIn(token,source)
        self.assertIn("path.name.casefold() not in",source)
        self.assertIn('"all_model_metrics.csv"',source)

        for token in [
            "FRESHNESS_WARNING_DAYS",
            "benchmark_eligible",
            "quality_audit",
            "rank_macro_f1",
            "rank_rmse",
            "rank_silhouette",
            "all_algorithms_benchmark_manifest.json",
            "paired_comparison_summary",
            "all_algorithms_paired_pairwise_tests.csv",
            "shared held-out row IDs",
            "binomtest",
        ]:
            self.assertIn(token, source)


    def test_classification_notebooks_share_identical_held_out_rows(self):
        names = [
            "03_Logistic_Regression.ipynb", "04_SVM.ipynb", "05_KNN.ipynb",
            "06_Naive_Bayes.ipynb", "07_Decision_Tree.ipynb",
        ]
        for name in names:
            notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
            source = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook["cells"] if cell["cell_type"] == "code"
            )
            self.assertIn("Shared, reproducible classification partitions", source, name)
            self.assertIn("EVALUATION_ROWS = 500 if FAST_DEMO else 10_000", source, name)
            self.assertIn('"row_id": X_test.index.to_numpy()', source, name)
            self.assertIn("X_calibration", source, name)

        comparison = json.loads((NOTEBOOKS / "09_Model_Comparison.ipynb").read_text(encoding="utf-8"))
        comparison_source = "\n".join(
            "".join(cell.get("source", []))
            for cell in comparison["cells"] if cell["cell_type"] == "code"
        )
        self.assertIn("all_algorithms_paired_classification_summary.csv", comparison_source)
        self.assertIn("all_algorithms_paired_pairwise_tests.csv", comparison_source)
        self.assertIn("paired_bootstrap_ci_low", comparison_source)
        self.assertIn("mcnemar_exact_p_value_accuracy", comparison_source)

    def test_model_comparison_is_self_contained_in_notebook(self):
        nb=json.loads((NOTEBOOKS/"09_Model_Comparison.ipynb").read_text(encoding="utf-8"))
        source="\n".join("".join(c.get("source",[])) for c in nb["cells"])
        self.assertNotIn("this notebook does not perform a paired statistical test", source.casefold())
        self.assertIn("Holm-Bonferroni", source)
        self.assertIn("run_mode_mismatch", source)
        for token in ["classification", "regression", "clustering",
                      "all_algorithms_source_audit.csv", "all_algorithms_quality_audit.csv",
                      "all_algorithms_benchmark_manifest.json"]:
            self.assertIn(token, source)
        self.assertFalse((ROOT/"build_model_comparison_notebook.py").exists())
        self.assertFalse((ROOT/"build_data_preparation_notebook.py").exists())
        self.assertFalse((ROOT/"build_colab_master_notebook.py").exists())


    def test_notebook_dependencies_are_installed_in_master_only(self):
        controller=json.loads((NOTEBOOKS/"00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source="\n".join("".join(c.get("source",[])) for c in controller["cells"] if c["cell_type"]=="code")
        self.assertIn("pip",source)
        self.assertIn("requirements-notebooks.txt",source)
        self.assertIn("pyarrow",(ROOT/"requirements-notebooks.txt").read_text(encoding="utf-8"))
        self.assertIn("ipykernel",(ROOT/"requirements-notebooks.txt").read_text(encoding="utf-8"))
        self.assertIn("scikit-learn==1.6.1",(ROOT/"requirements-notebooks.txt").read_text(encoding="utf-8"))
        for path in NOTEBOOKS.glob("*.ipynb"):
            nb=json.loads(path.read_text(encoding="utf-8"))
            code="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
            self.assertNotIn("%pip",code,path.name)

    def test_master_runner_is_clean_and_algorithm_notebooks_keep_saved_outputs(self):
        for path in NOTEBOOKS.glob("*.ipynb"):
            nb=json.loads(path.read_text(encoding="utf-8"))
            code_cells=[cell for cell in nb["cells"] if cell["cell_type"]=="code"]
            for cell in nb["cells"]:
                self.assertTrue("".join(cell.get("source",[])).strip(),path.name)
            if path.name == "00_Run_All_Notebooks_Colab.ipynb":
                for cell in code_cells:
                    self.assertIsNone(cell.get("execution_count"),path.name)
                    self.assertEqual(cell.get("outputs",[]),[],path.name)
            else:
                for cell in code_cells:
                    self.assertIsNotNone(cell.get("execution_count"),path.name)
                    self.assertFalse(any(
                        output.get("output_type")=="error"
                        for output in cell.get("outputs",[])
                    ),path.name)
                self.assertGreater(
                    sum(len(cell.get("outputs",[])) for cell in code_cells),0,path.name
                )

    def test_dashboard_uses_fresh_metrics_and_dynamic_benchmark_highlights(self):
        app = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        helper = (ROOT / "src" / "benchmark_metrics.py").read_text(encoding="utf-8")
        self.assertIn("load_benchmark_metrics", app)
        self.assertIn("metrics_fingerprint", app)
        self.assertIn("latest_per_model_mtime", helper)
        self.assertNotIn("89.70%", app)
        self.assertNotIn("0.779", app)
        self.assertIn("provisional_artifact_repair_refit", app)
        self.assertIn("smoke-mode validation", app)

    def test_logistic_saga_search_has_bounded_full_run_budget(self):
        notebook = json.loads((NOTEBOOKS / "03_Logistic_Regression.ipynb").read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertIn("max_iter=800", source)
        self.assertIn('"sample_size": min(SAMPLE_ROWS, 20_000), "n_iter": 2', source)

    def test_ci_runs_saved_model_artifact_validation(self):
        workflow = (ROOT / ".github" / "workflows" / "build-test.yml").read_text(encoding="utf-8")
        self.assertIn("tests/dashboard_smoke_check.py", workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("permissions:", workflow)
        self.assertIn("python -m compileall -q src dashboard tests streamlit_app.py", workflow)
        self.assertIn("python -m unittest discover -s tests -v", workflow)

    def test_dashboard_exists_and_has_advanced_pages(self):
        app=(ROOT/"dashboard"/"app.py").read_text(encoding="utf-8")
        self.assertTrue((ROOT/"dashboard"/"app.py").is_file())
        for page in ["Data Quality Studio","Model Advisor","Explainability & Importance","Anomaly Detection",
          "Prediction Studio","Live Prediction Stream","Performance Lab","Model Monitoring"]:
            self.assertIn(page,app)

    def test_cloud_deployment_files_exist(self):
        self.assertTrue((ROOT/".streamlit"/"config.toml").is_file())
        self.assertTrue((ROOT/".github"/"workflows"/"build-test.yml").is_file())
        self.assertTrue((ROOT/"DEPLOYMENT_GUIDE.md").is_file())
        self.assertTrue((ROOT/"streamlit_app.py").is_file())
        self.assertTrue((ROOT/"runtime.txt").is_file())
        self.assertTrue((ROOT/".streamlit"/"config.toml").is_file())

    def test_required_advanced_modules_exist(self):
        for name in ["feature_engineering.py","imbalance.py","monitoring.py","advanced_experiments.py",
          "explainability.py","model_advisor.py","anomaly_detection.py","data_cleaning.py",
          "performance.py","streaming.py","algorithm_experiment_utils.py"]:
            self.assertTrue((ROOT/"src"/name).exists(),name)

    def test_team_collaboration_templates_exist(self):
        self.assertTrue((ROOT/"CONTRIBUTING.md").is_file())
        self.assertTrue((ROOT/"TEAM_CONTRIBUTIONS.md").is_file())

    def test_shap_dependency_declared_for_dashboard(self):
        self.assertIn("shap",(ROOT/"requirements.txt").read_text(encoding="utf-8").lower())

    def test_docker_packaging_files_are_removed(self):
        docker_files = [
            "Dockerfile", ".dockerignore", "compose.yaml", "compose.yml",
            "docker-compose.yml", "docker-compose.yaml", "requirements-docker.txt",
            "DOCKER_GUIDE.md", "RUN_DOCKER.bat",
        ]
        for name in docker_files:
            self.assertFalse((ROOT / name).exists(), f"Obsolete container file remains: {name}")
        workflow = (ROOT / ".github" / "workflows" / "build-test.yml").read_text(encoding="utf-8").lower()
        self.assertNotIn("docker", workflow)


    def test_runner_preflight_uses_code_hash_and_clears_saved_outputs(self):
        notebook=json.loads((NOTEBOOKS/"00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source="\\n".join("".join(c.get("source",[])) for c in notebook["cells"] if c["cell_type"]=="code")
        self.assertIn("notebook_code_sha256",source)
        self.assertIn("ClearOutputPreprocessor.enabled=True",source)
        self.assertIn("expected_code_sha256",source)


    def test_logistic_confidence_helper_is_defined_before_validation_call(self):
        notebook = json.loads((NOTEBOOKS / "03_Logistic_Regression.ipynb").read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        definition = "def deployed_predict_with_confidence("
        validation_call = "deployed_predict_with_confidence(deploy_sample, low_confidence_threshold=1.5)"
        self.assertIn(definition, code)
        self.assertIn(validation_call, code)
        self.assertLess(code.index(definition), code.index(validation_call))


    def test_all_notebook_code_cells_are_valid_python_syntax(self):
        for path in NOTEBOOKS.glob("*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") == "code":
                    ast.parse("".join(cell.get("source", [])), filename=f"{path.name}:cell{index}")

    def test_master_runner_preflights_python_syntax_before_execution(self):
        notebook = json.loads((NOTEBOOKS / "00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("import ast", source)
        self.assertIn("ast.parse(", source)
        self.assertIn("code_sha256", source)

    def test_master_runner_safely_refreshes_only_generated_artifact_changes(self):
        notebook = json.loads((NOTEBOOKS / "00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("generated_artifact_backup_", source)
        self.assertIn("protected_changes", source)
        self.assertIn("--untracked-files=all", source)
        self.assertIn("generated_untracked_paths", source)
        self.assertIn("source_file.unlink()", source)
        self.assertIn('"restore"', source)
        self.assertIn('"pull"', source)
        self.assertLess(source.index('"restore"'), source.index('"pull"'))
        self.assertIn("artifacts/", source)


    def test_master_runner_packages_only_current_run_outputs(self):
        notebook = json.loads((NOTEBOOKS / "00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("stale_files_excluded", source)
        self.assertIn("path.stat().st_mtime >= RUN_STARTED_EPOCH - 2", source)
        self.assertIn("Pre-existing stale files excluded", source)


    def test_master_runner_rejects_stale_dataset_and_prediction_handoffs(self):
        notebook = json.loads((NOTEBOOKS / "00_Run_All_Notebooks_Colab.ipynb").read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("EXPECTED_PREDICTION_FILES", source)
        for filename in [
            "linear_regression_test_predictions.csv",
            "logistic_regression_test_predictions.csv",
            "svm_test_predictions.csv",
            "knn_test_predictions.csv",
            "naive_bayes_test_predictions.csv",
            "decision_tree_test_predictions.csv",
            "kmeans_test_assignments.csv",
        ]:
            self.assertIn(filename, source)
        self.assertIn("prediction_path.stat().st_mtime < RUN_STARTED_EPOCH - 2", source)
        self.assertIn("output_path.stat().st_mtime < RUN_STARTED_EPOCH - 2", source)


if __name__=="__main__": unittest.main()

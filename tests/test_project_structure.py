
import json
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
class ProjectStructureTests(unittest.TestCase):
    def test_all_notebooks_are_valid_json(self):
        files=sorted((ROOT/"notebooks").glob("*.ipynb"))
        self.assertGreaterEqual(len(files),10)
        for path in files:
            nb=json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"],4)
            self.assertGreater(len(nb["cells"]),0)
    def test_required_notebooks_exist(self):
        names={p.name for p in (ROOT/"notebooks").glob("*.ipynb")}
        for name in ["01_Linear_Regression.ipynb","02_Logistic_Regression.ipynb","03_SVM.ipynb",
                     "04_KNN.ipynb","05_Naive_Bayes.ipynb","06_Decision_Tree.ipynb",
                     "07_KMeans.ipynb","08_EDA.ipynb","09_Model_Comparison.ipynb","10_Advanced_Experiments.ipynb"]:
            self.assertIn(name,names)
    def test_advanced_experiments_notebook_exists(self):
        path=ROOT/"notebooks"/"10_Advanced_Experiments.ipynb"
        self.assertTrue(path.is_file())
        nb=json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"],4)
    def test_colab_runner_exists(self):
        self.assertTrue((ROOT/"00_Colab_Run_All.ipynb").is_file())
    def test_supervised_notebooks_use_five_fold_cv(self):
        for name in ["01_Linear_Regression.ipynb","02_Logistic_Regression.ipynb","03_SVM.ipynb",
                     "04_KNN.ipynb","05_Naive_Bayes.ipynb","06_Decision_Tree.ipynb"]:
            notebook=json.loads((ROOT/"notebooks"/name).read_text(encoding="utf-8"))
            source="\n".join("".join(cell.get("source",[])) for cell in notebook["cells"] if cell["cell_type"]=="code")
            self.assertIn("CV_SPLITS = 2 if FAST_DEMO else 5",source)
            self.assertIn("cv_splits=CV_SPLITS",source)
            self.assertIn("run_supervised_variants",source)
            self.assertIn("_cv_trials.csv",source)
            self.assertIn("_variants.csv",source)
    def test_dashboard_exists(self):
        self.assertTrue((ROOT/"dashboard"/"app.py").is_file())
    def test_cloud_deployment_files_exist(self):
        self.assertTrue((ROOT/".streamlit"/"config.toml").is_file())
        self.assertTrue((ROOT/".github"/"workflows"/"build-test.yml").is_file())
        self.assertTrue((ROOT/"DEPLOYMENT_GUIDE.md").is_file())
        dockerfile=(ROOT/"Dockerfile").read_text(encoding="utf-8")
        self.assertIn("PORT", dockerfile)
    def test_model_comparison_excludes_consolidated_metrics(self):
        nb=json.loads((ROOT/"notebooks"/"09_Model_Comparison.ipynb").read_text(encoding="utf-8"))
        code="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
        self.assertIn('METRICS_DIR.glob("*_metrics.csv")', code)
    def test_colab_metrics_are_created_before_summary(self):
        nb=json.loads((ROOT/"00_Colab_Run_All.ipynb").read_text(encoding="utf-8"))
        sources=["".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code"]
        aggregate=next(i for i,s in enumerate(sources) if "all_metrics = pd.concat" in s)
        summary=next(i for i,s in enumerate(sources) if "summary_lines =" in s)
        self.assertLessEqual(aggregate, summary)
    def test_notebook_dependencies_are_installed_once_by_colab_controller(self):
        controller=json.loads((ROOT/"00_Colab_Run_All.ipynb").read_text(encoding="utf-8"))
        controller_source="\n".join("".join(c.get("source",[])) for c in controller["cells"] if c["cell_type"]=="code")
        requirements=(ROOT/"requirements.txt").read_text(encoding="utf-8")
        self.assertIn("pip', 'install'", controller_source)
        self.assertIn("requirements.txt", controller_source)
        self.assertIn("scikit-learn==1.6.1", requirements)
        for path in (ROOT/"notebooks").glob("*.ipynb"):
            notebook=json.loads(path.read_text(encoding="utf-8"))
            source="\n".join("".join(c.get("source",[])) for c in notebook["cells"] if c["cell_type"]=="code")
            self.assertNotIn("%pip", source, path.name)

    def test_colab_controller_runs_advanced_experiments(self):
        nb=json.loads((ROOT/"00_Colab_Run_All.ipynb").read_text(encoding="utf-8"))
        source="\n".join("".join(c.get("source",[])) for c in nb["cells"] if c["cell_type"]=="code")
        self.assertIn("10_Advanced_Experiments.ipynb", source)

    def test_required_advanced_modules_exist(self):
        for name in ["feature_engineering.py","imbalance.py","monitoring.py","advanced_experiments.py",
                     "explainability.py","model_advisor.py","anomaly_detection.py","data_cleaning.py",
                     "performance.py","streaming.py","algorithm_experiment_utils.py"]:
            self.assertTrue((ROOT/"src"/name).exists(), name)

    def test_algorithm_notebooks_cover_multiple_estimator_families(self):
        names=["01_Linear_Regression.ipynb","02_Logistic_Regression.ipynb","03_SVM.ipynb",
               "04_KNN.ipynb","05_Naive_Bayes.ipynb","06_Decision_Tree.ipynb"]
        for name in names:
            notebook=json.loads((ROOT/"notebooks"/name).read_text(encoding="utf-8"))
            source="\n".join("".join(cell.get("source",[])) for cell in notebook["cells"] if cell["cell_type"]=="code")
            self.assertIn("specifications =",source,name)
            self.assertIn("run_supervised_variants",source,name)
            self.assertIn("classification_holdout_metrics" if name!="01_Linear_Regression.ipynb" else "regression_holdout_metrics",
                          source,name)
        kmeans=json.loads((ROOT/"notebooks"/"07_KMeans.ipynb").read_text(encoding="utf-8"))
        kmeans_source="\n".join("".join(cell.get("source",[])) for cell in kmeans["cells"] if cell["cell_type"]=="code")
        for estimator in ["KMeans","MiniBatchKMeans","BisectingKMeans","ParameterSampler"]:
            self.assertIn(estimator,kmeans_source)

    def test_dashboard_has_all_advanced_pages(self):
        app=(ROOT/"dashboard"/"app.py").read_text(encoding="utf-8")
        for page in ["Data Quality Studio","Model Advisor","Explainability & Importance","Anomaly Detection",
                     "Prediction Studio","Live Prediction Stream","Performance Lab","Model Monitoring"]:
            self.assertIn(page, app)

    def test_team_collaboration_templates_exist(self):
        self.assertTrue((ROOT/"CONTRIBUTING.md").is_file())
        self.assertTrue((ROOT/"TEAM_CONTRIBUTIONS.md").is_file())

    def test_cloud_entrypoint_and_workflow_exist(self):
        self.assertTrue((ROOT/"streamlit_app.py").exists())
        self.assertTrue((ROOT/"runtime.txt").exists())
        self.assertTrue((ROOT/".github"/"workflows"/"build-test.yml").exists())
        self.assertIn("docker build",(ROOT/".github"/"workflows"/"build-test.yml").read_text(encoding="utf-8"))

    def test_shap_dependency_declared_for_cloud_and_docker(self):
        self.assertIn("shap",(ROOT/"requirements.txt").read_text(encoding="utf-8").lower())
        self.assertIn("shap",(ROOT/"requirements-docker.txt").read_text(encoding="utf-8").lower())

if __name__=="__main__": unittest.main()

# ForestIQ — Team Responsibilities & Work Allocation

**Project:** ForestIQ — Pattern Recognition & Machine Learning Lab  
**Repository:** https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab  
**Team size:** 7 students  
**Allocation date:** 22 December 2026  
**Status:** Approved team allocation plan; completion must be verified by each owner.

This file is the canonical project record of the agreed division of work. It defines who owns each notebook, source module, shared workstream, report section, and presentation section. An assignment is not, by itself, proof that the task has been completed.

## 1. Primary allocation — notebooks and source modules

| Team member | Assigned notebooks | Assigned `src/` modules | Primary responsibility |
|---|---|---|---|
| **Muhammad Mostafa Saadawy Amin** | 00 — Run All Notebooks / Colab master runner | `data_validation.py` | All dashboards, data validation, project integration, and integration testing. |
| **Mohamad Mohey Mohamad Shehata** | 03 — Logistic Regression; 04 — SVM | `anomaly_detection.py`, `artifact_compat.py`, `benchmark_metrics.py` | Logistic Regression and SVM experiments, anomaly detection, model-artifact compatibility, and benchmark metric utilities. |
| **Mohamad Ali Khalifa Ismaiel** | 01 — Data Preparation; 02 — Linear Regression | `advanced_experiments.py`, `algorithm_experiment_utils.py`, `data_cleaning.py` | Dataset preparation, data cleaning, Linear Regression, and shared experiment utilities. |
| **Mohamed Emad Soliman Abd-Elrahman** | 05 — KNN; 06 — Naive Bayes | `evaluation.py`, `explainability.py` | KNN and Naive Bayes experiments, evaluation metrics, and explainability. |
| **Youssef Khairy Youssef Mahmoud** | 07 — Decision Tree; 09 — Model Comparison (primary owner) | `feature_engineering.py`, `imbalance.py` | Decision Tree experiments, feature engineering, class-imbalance handling, and primary responsibility for model comparison. |
| **Mostafa Mahmoud Mohamed Shehata** | 08 — K-Means | `model_advisor.py`, `monitoring.py`, `performance.py`, `streaming.py` | K-Means, model advisor, monitoring, performance analysis, streaming simulation, runtime, and deployment. |
| **Mohamed Mahmoud Hassan-Wafdy Mohamad** | Limited contribution to 09 — Model Comparison | No separately assigned `src/` module | Review the final comparison summary, write the main conclusions/limitations, and prepare the closing presentation slide. |

### Notebook 00–09 coverage

| Notebook | Study | Owner |
|---:|---|---|
| 00 | Run All Notebooks / Colab master runner | Muhammad Mostafa |
| 01 | Data Preparation | Mohamad Ali |
| 02 | Linear Regression | Mohamad Ali |
| 03 | Logistic Regression | Mohamad Mohey |
| 04 | SVM | Mohamad Mohey |
| 05 | KNN | Mohamed Emad |
| 06 | Naive Bayes | Mohamed Emad |
| 07 | Decision Tree | Youssef |
| 08 | K-Means | Mostafa Mahmoud |
| 09 | Model Comparison | Youssef (primary); Mohamed Mahmoud (limited review and conclusion contribution) |

**Notebook 09 split:** Youssef owns execution, result consolidation, metrics, and the comparison charts. Mohamed Mahmoud reviews the completed comparison table, identifies the best model according to the reported metrics, records a key observation and a limitation, and prepares the conclusion slide. This limited contribution does not make him the owner of the complete notebook.

**Shared integration file:** `src/__init__.py` is a package/integration file, not a separate algorithm module. Changes to it are reviewed as part of integration by Muhammad Mostafa and the relevant module owner.

## 2. Shared project workstreams

| Workstream | Owner(s) | Expected output |
|---|---|---|
| Dashboard integration | Muhammad Mostafa | Review all dashboard pages, navigation, charts, artifact/metric loading, `streamlit_app.py`, and the `dashboard/` package. |
| Tests and quality assurance | Every member for their assigned notebook/modules; Muhammad Mostafa for integration tests | Run assigned notebooks end-to-end, validate results and metrics, test owned source modules, record issues and fixes; run integration/smoke tests before release. |
| GitHub Actions, runtime, deployment | Mostafa Mahmoud | Review `.github/workflows/build-test.yml`, Python/runtime compatibility, `runtime.txt`, and deployment configuration. |
| Dependencies | Mostafa Mahmoud + Muhammad Mostafa | Review `requirements.txt`, `requirements-notebooks.txt`, and `requirements-dev.txt`; check separation and compatibility of dashboard and notebook environments. |
| README and project guide | Muhammad Mostafa + Mohamad Ali | Mohamad Ali reviews dataset/preprocessing/run descriptions; Muhammad Mostafa coordinates final wording, links, and dashboard references. |
| Dashboard guide | Muhammad Mostafa | Explain dashboard navigation, comparisons, prediction features, and interactive tools. |
| Deployment guide | Mostafa Mahmoud | Explain environment setup, application launch/deployment, and known runtime limitations. |
| Feature Engineering guide | Youssef + Mohamad Ali | Document cleaning, transformations, feature creation, imbalance handling, and feature-engineering experiments. |
| Screenshots and charts | Muhammad Mostafa + Youssef | Capture real dashboard screenshots and prepare benchmark/result charts. |
| Final ZIP and submission package | Muhammad Mostafa + Mostafa Mahmoud | Review ZIP contents/size, report, links, requirements files, and final project version. |

## 3. Report and presentation ownership

Each member prepares and checks the section corresponding to their assigned work:

| Team member | Report / presentation section |
|---|---|
| Muhammad Mostafa | Project idea and architecture, data validation, dashboard, and system integration. |
| Mohamad Mohey | Logistic Regression, SVM, anomaly detection, and model-artifact compatibility. |
| Mohamad Ali | Dataset, data preparation, data cleaning, and Linear Regression. |
| Mohamed Emad | KNN, Naive Bayes, evaluation metrics, and explainability. |
| Youssef | Decision Tree, feature engineering, imbalance handling, and model-comparison results. |
| Mostafa Mahmoud | K-Means, Model Advisor, monitoring, streaming simulation, and deployment. |
| Mohamed Mahmoud | Review the final comparison summary, write the conclusion and limitations, and prepare the closing slide only. |

The project report should use a common voice and consistent terminology. Each section owner verifies the technical accuracy of their section; Muhammad Mostafa coordinates integration of the final report. All members participate in project-wide presentation and discussion preparation.

## 4. Required checks before a member marks their part complete

Every owner must:
1. Run their assigned notebook from the first relevant cell through the final outputs.
2. Check that the metrics, plots, and conclusions match the saved results.
3. Test the assigned `src/` modules and document any required commands or dependencies.
4. Record issues found and how they were resolved.
5. Confirm that the work is ready to be integrated and explainable during the individual discussion.

Integration rules:
- Muhammad Mostafa integrates changes and runs the project-level checks.
- Mostafa Mahmoud checks CI, runtime, dependencies, and deployment readiness.
- Do not merge untested changes or code containing personal machine-specific paths.
- The integration owner does not replace the file owner's technical review.

## 5. Mohamed Mahmoud's intentionally limited scope

Mohamed Mahmoud Hassan-Wafdy Mohamad has a deliberately small and clearly bounded assignment:
1. Review the final model-comparison table after Youssef has produced the results.
2. Write the short conclusion: best model according to the selected metrics, one key observation, and one important limitation.
3. Prepare the closing presentation slide.

No full notebook and no independent `src/` module are assigned to him under this plan.

## 6. Submission deliverables

| Deliverable | Preparation / review owner |
|---|---|
| Source Code ZIP (maximum 10 MB) | Muhammad Mostafa + Mostafa Mahmoud |
| Project Report PDF (2–3 pages) | Each member reviews their section; Muhammad Mostafa integrates |
| GitHub repository link | Muhammad Mostafa |
| Dataset source, README, and requirements | Mohamad Ali + Mostafa Mahmoud |
| Dashboard screenshots and results | Muhammad Mostafa + Youssef |
| Implemented requirements and potential bonus features | Each member checks their scope; Muhammad Mostafa consolidates |
| Team contribution declarations | Each member confirms their actual completed tasks and evidence |
| Optional demo video | Muhammad Mostafa coordinates; all members participate as needed |

## 7. Assignment plan versus completed contribution

This is the team's agreed allocation. It must not be treated as a statement that every assigned item is already finished. Before the team leader submits:
- each member must confirm the tasks they actually completed;
- each member should provide evidence (notebook, source file, commit/PR, result, report section, or presentation slide);
- any unfinished or reassigned work must be reflected accurately;
- the final list must be checked against the official course requirements handout.

**All students are expected to understand the complete project and be ready for the individual discussion**, not only their assigned notebook or source files.

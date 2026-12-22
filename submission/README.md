# ForestIQ — Source Code Submission Archive

This archive contains the project source, ten notebooks, dashboard, tests, requirements, documentation, report and visual evidence.

## Run the application
Use Python 3.14 and install:
    python -m pip install -r requirements.txt
    streamlit run streamlit_app.py

For notebook execution, install the extra dependencies with:
    python -m pip install -r requirements-notebooks.txt

## Dataset
The app uses the UCI Covertype dataset and scikit-learn fetch_covtype for download. Dataset files are not bundled.

## Why trained model files are not included
The full trained model directory is larger than the direct-upload 10 MB limit. To keep the source archive within the stated limit, artifacts/models/*.joblib is excluded. The notebook dependency set uses scikit-learn 1.6.1 for reproducible experiment reruns; the Streamlit runtime uses the separately pinned environment in requirements.txt. The complete public GitHub repository retains the model bundles. For a fully pre-trained dashboard, clone the complete repository. Alternatively, run notebooks 00–09 to regenerate the artifacts before using inference pages.

## Project links
- Repository: https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab
- Live dashboard: https://patternrecognitionmllab.streamlit.app/
- Dataset: https://archive.ics.uci.edu/dataset/31/covertype
- Visual report: reports/FORESTIQ_PROJECT_REPORT_VISUAL.pdf

See reports/SUBMISSION_REQUIREMENTS_MATRIX.md for the evidence-based submission checklist and limitations.

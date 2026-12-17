"""Offline UI smoke test for all ForestIQ pages and core inference actions."""
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
os.environ["FORESTIQ_SMOKE_TEST"] = "1"

pages = [
    "Overview",
    "Dataset Explorer",
    "Model Arena",
    "Model Advisor",
    "Explainability & Importance",
    "Anomaly Detection",
    "Algorithm Guide",
    "Prediction Studio",
    "Clustering Studio",
    "Experiment Monitor",
    "Model Monitoring",
]

for page in pages:
    at = AppTest.from_file(str(APP), default_timeout=120).run(timeout=120)
    at.sidebar.radio[0].set_value(page)
    at.run(timeout=120)
    errors = [error.message for error in at.exception]
    assert not errors, f"{page}: {errors}"
    print(page + ": PASS", flush=True)

    if page == "Prediction Studio":
        assert len(at.button) >= 1, "Prediction button was not rendered."
        at.button[0].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Prediction inference: PASS", flush=True)

    if page == "Clustering Studio":
        assert len(at.button) >= 1, "Clustering button was not rendered."
        at.button[0].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("K-Means assignment: PASS", flush=True)

    if page == "Explainability & Importance":
        assert len(at.button) >= 3, "Explainability actions were not rendered."
        at.button[0].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Permutation feature importance: PASS", flush=True)
        at.button[2].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Local sensitivity explanation: PASS", flush=True)

    if page == "Anomaly Detection":
        assert len(at.button) >= 1, "Anomaly detection action was not rendered."
        at.button[0].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Isolation Forest detection: PASS", flush=True)

print("ALL_SECTIONS_AND_INFERENCE_PASS", flush=True)
# Verify the Streamlit Community Cloud entry point as a separate script.
entrypoint = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run(timeout=120)
assert not entrypoint.exception, [error.message for error in entrypoint.exception]
print("Streamlit Cloud entry point: PASS", flush=True)

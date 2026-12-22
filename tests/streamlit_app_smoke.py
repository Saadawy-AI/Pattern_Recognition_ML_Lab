
"""Offline UI smoke test for all ForestIQ pages and core inference actions."""
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
os.environ["FORESTIQ_SMOKE_TEST"] = "1"

pages = [
    "Overview",
    "Algorithm Results",
    "All Algorithms Comparison",
    "Dataset Explorer",
    "Data Quality Studio",
    "Model Arena",
    "Model Advisor",
    "Explainability & Importance",
    "Anomaly Detection",
    "Algorithm Guide",
    "Prediction Studio",
    "Live Prediction Stream",
    "Clustering Studio",
    "Experiment Monitor",
    "Performance Lab",
    "Model Monitoring",
]

for page in pages:
    at = AppTest.from_file(str(APP), default_timeout=120).run(timeout=120)
    if page in {"Overview", "Algorithm Results", "All Algorithms Comparison"}:
        at.sidebar.radio[0].set_value(page)
    else:
        at.sidebar.selectbox[0].set_value(page)
    at.run(timeout=120)
    errors = [error.message for error in at.exception]
    assert not errors, f"{page}: {errors}"
    visible_errors = [element.value for element in at.error]
    assert not visible_errors, f"{page} displayed application errors: {visible_errors}"
    print(page + ": PASS", flush=True)

    if page == "Prediction Studio":
        assert len(at.button) >= 1, "Prediction button was not rendered."
        at.button[0].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Batch prediction inference: PASS", flush=True)
        source_radio = next(item for item in at.radio if item.label == "Prediction input")
        source_radio.set_value("Manual single-row form").run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        submit_manual = next((item for item in at.button if item.label == "Save manual observation"), None)
        assert submit_manual is not None, "Manual input form submit button was not rendered."
        submit_manual.click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        generate_manual = next((item for item in at.button if item.label == "✨ Generate predictions"), None)
        assert generate_manual is not None, "Manual prediction action was not rendered."
        generate_manual.click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Manual single-row prediction: PASS", flush=True)

    if page == "Live Prediction Stream":
        print("Live stream page render: PASS (scoring logic is unit-tested)", flush=True)

    if page == "Performance Lab":
        assert len(at.button) >= 1, "Performance benchmark action was not rendered."
        at.button[0].click().run(timeout=120)
        assert not at.exception, [error.message for error in at.exception]
        print("Local performance benchmark: PASS", flush=True)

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

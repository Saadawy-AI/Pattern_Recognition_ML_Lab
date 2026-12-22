"""Single Streamlit Community Cloud entry point for ForestIQ."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Execute on every Streamlit rerun; a normal import would be cached by Python.
runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")

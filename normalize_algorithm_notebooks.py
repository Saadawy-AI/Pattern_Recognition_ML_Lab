import json
from pathlib import Path
import nbformat

root=Path(__file__).resolve().parent
for p in sorted((root/"notebooks").glob("0[1-7]_*.ipynb")):
    nb=nbformat.read(p,as_version=4)
    for c in nb.cells:
        if c.cell_type!="code": continue
        src=c.source
        src=src.replace(
            'PROJECT_ROOT = Path.cwd()\nif not (PROJECT_ROOT / "src").is_dir():\n    raise FileNotFoundError("Run this notebook from the extracted project root.")',
            'PROJECT_ROOT = Path.cwd()\nwhile not (PROJECT_ROOT / "src").is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:\n    PROJECT_ROOT = PROJECT_ROOT.parent\nif not (PROJECT_ROOT / "src").is_dir():\n    raise FileNotFoundError("Could not locate the project root (folder containing src/).")'
        )
        src=src.replace(
            'ROOT = Path.cwd()\nif not (ROOT / "src").is_dir():\n    raise FileNotFoundError("Run this notebook from the extracted project root.")',
            'ROOT = Path.cwd()\nwhile not (ROOT / "src").is_dir() and ROOT != ROOT.parent:\n    ROOT = ROOT.parent\nif not (ROOT / "src").is_dir():\n    raise FileNotFoundError("Could not locate the project root (folder containing src/).")'
        )
        c.source=src
    nbformat.write(nb,p)
print("Normalized notebook cell IDs and made project-root detection robust.")

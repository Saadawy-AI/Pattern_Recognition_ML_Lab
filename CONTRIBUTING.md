
# Contributing to ForestIQ

Thank you for helping improve the Pattern Recognition ML Lab.

## Team workflow

1. Create a feature branch from main: feature/<short-description>.
2. Keep each pull request focused and describe the problem, implementation and validation.
3. Add or update unit tests for changes to data cleaning, prediction, model evaluation or monitoring.
4. Run the checks locally before opening a pull request:

       python -m compileall -q src dashboard tests streamlit_app.py
       python -m unittest discover -s tests -v
       python tests/streamlit_app_smoke.py

5. Request review from another team member and resolve review comments before merging.
6. Never commit credentials, private datasets, user information, local caches or environment files.
7. Do not change reported model scores manually. Generate metrics from the notebooks and retain the original experiment outputs.

## Pull request checklist

- [ ] Scope and rationale are described.
- [ ] Relevant tests were added or updated.
- [ ] Unit and Streamlit smoke tests pass.
- [ ] Documentation and screenshots are updated when behavior changes.
- [ ] Dataset splits and preprocessing remain leakage-safe.
- [ ] No private data, credentials or unsupported performance claims are included.

## GitHub collaboration setup

The repository owner can invite each teammate from GitHub:
Settings → Collaborators (or Collaborators and teams) → Add people. Assign only the access level needed for the work. Record each person's actual GitHub username, reviewed contribution and related pull request in TEAM_CONTRIBUTIONS.md. Do not list someone as a contributor until their work is verified.

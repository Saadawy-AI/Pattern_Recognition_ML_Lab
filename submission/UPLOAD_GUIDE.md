# ForestIQ — Final Upload Guide

All prepared submission files are collected in this folder.

## Form fields

| Form field | Value / action |
|---|---|
| GitHub Repository | https://github.com/Saadawy-AI/Pattern_Recognition_ML_Lab |
| Source Code ZIP (≤ 10 MB) | Upload `ForestIQ_Source_Code.zip` from this folder (4.96 MiB). The current rebuilt archive passed separate Microsoft Defender custom scans of the source staging folder and final ZIP. |
| Google Drive alternative for ZIP | Leave blank because the ZIP is within the 10 MB limit. |
| Project Report PDF (≤ 5 MB) | Upload `FORESTIQ_PROJECT_REPORT_VISUAL.pdf` (3 pages, about 181 KB). |
| Demo / presentation link | https://patternrecognitionmllab.streamlit.app/ (interactive dashboard, not a recorded video). |

## Files in this folder

- `ForestIQ_Source_Code.zip` — current rebuilt source archive; integrity, size, team roster and Defender checks passed.
- `FORESTIQ_PROJECT_REPORT_VISUAL.pdf` — required three-page report.
- `dashboard_overview.png` — real screenshot of the deployed dashboard.
- `PROJECT_README.md` — project README and launch instructions.
- `requirements.txt`, `requirements-notebooks.txt`, `requirements-dev.txt` — dependency sets.
- `TEAM_RESPONSIBILITIES.md` — approved work allocation.
- `TEAM_CONTRIBUTIONS.md` — assigned work and per-member completion-evidence table.
- `SUBMISSION_REQUIREMENTS_MATRIX.md` — requirement-by-requirement evidence and caveats.
- `FINAL_FORM_DETAILS.md` — prepared project facts and form text.
- `READY_TO_SUBMIT.md` — readiness status.
- `ARCHIVE_MANIFEST.txt` — ZIP size, SHA256 and inventory.
- `SOURCE_ZIP_STATUS.md` — security verification record.

## Important disclosure

The source archive excludes large trained model binaries under `artifacts/models/` to comply with the 10 MB limit; the full GitHub repository retains them. The UCI dataset is downloaded at runtime.

The live-stream page is a replay simulator, not a production Kafka/MQTT connection. Monitoring runs on demand and is not scheduled production alerting.

Each student must confirm that the contribution statement reflects the work actually completed. Also compare the project against the official course requirements handout; formal rubric compliance and bonus eligibility should not be claimed without that comparison.

After submission succeeds, save the platform receipt.

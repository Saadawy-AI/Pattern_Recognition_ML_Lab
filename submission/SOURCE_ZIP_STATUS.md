# Source ZIP — Security Verification

**File:** `ForestIQ_Source_Code.zip`  
**Location:** `submission/ForestIQ_Source_Code.zip`  
**Compressed size:** 5,198,560 bytes (4.96 MiB)  
**SHA256:** `d97c5b1a6c2c0adb88a2109e2ff670eb1476264ce61f14a07be4189947f44112`

## Verification result — 22 December 2026

- Source staging folder scanned with Microsoft Defender custom scan: **Found no threats**.
- Final ZIP scanned separately with Microsoft Defender custom scan: **Found no threats**.
- Microsoft Defender process exit code: **0**.
- ZIP integrity test: **PASS**.
- Team roster and approved responsibility allocation inside archive: **PASS**.
- Upload size limit (10 MiB): **PASS**.
- Files included: **193**.

## Contents and exclusions

The archive contains source code, ten notebooks, Streamlit dashboard, tests, dependencies, documentation, project report, dashboard evidence, and team allocation documents.

Large trained model binaries under `artifacts/models/` are excluded to remain below the direct-upload size limit. The full public GitHub repository retains them. Dataset files are fetched from UCI at runtime and are not bundled.

## Previous detection

An earlier download of the archive was quarantined by Defender as `Trojan:Script/Ulthar.A!ml`. That archive was not restored or exempted. The current ZIP was rebuilt from the staged source directory after the directory passed a Defender scan, and the newly created ZIP also passed a separate Defender scan.

**Current disposition:** The newly rebuilt ZIP is present in this folder and passed the scans above. Do not substitute an older quarantined copy.

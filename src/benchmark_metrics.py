"""Load the newest available benchmark metrics without preferring stale snapshots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def metrics_fingerprint(metrics_dir: str | Path) -> tuple[tuple[str, int, int], ...]:
    """Return a cache key that changes when any metrics CSV is added or updated."""
    directory = Path(metrics_dir)
    if not directory.is_dir():
        return ()
    fingerprint = []
    for path in sorted(directory.glob("*.csv")):
        try:
            stat = path.stat()
        except OSError:
            continue
        fingerprint.append((path.name, stat.st_mtime_ns, stat.st_size))
    return tuple(fingerprint)


def _read_metrics(path: Path) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError):
        return None
    return frame if not frame.empty else None


def _exclude_legacy_snapshot_rows(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """Remove rows copied from the archived ALL_MODEL_METRICS.csv snapshot."""
    if frame is None or frame.empty:
        return frame
    legacy = pd.Series(False, index=frame.index)
    for column in ("source_file", "algorithm_id"):
        if column in frame.columns:
            values = frame[column].astype(str).str.strip().str.casefold()
            legacy |= values.eq("all_model_metrics.csv")
    filtered = frame.loc[~legacy].copy()
    return filtered if not filtered.empty else None


def _exclude_smoke_rows(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """Exclude smoke/provisional records from dashboard benchmark leaderboards."""
    if frame is None or frame.empty:
        return frame

    excluded = pd.Series(False, index=frame.index)
    for column in ("run_mode", "execution_mode"):
        if column in frame.columns:
            values = frame[column].astype(str).str.strip().str.casefold()
            excluded |= values.eq("smoke")
            excluded |= values.str.contains("provisional_artifact_repair", regex=False)
    if "benchmark_eligible" in frame.columns:
        eligible = frame["benchmark_eligible"].astype(str).str.strip().str.casefold()
        excluded |= eligible.isin({"false", "0", "no"})

    filtered = frame.loc[~excluded].copy()
    return filtered if not filtered.empty else None



def _canonical_export_matches_source_manifest(metrics_dir: Path) -> bool:
    """Verify the model-level inputs used to build the consolidated benchmark.

    This content-based provenance check is stable across Git clones and deployment
    environments where file modification times may not be preserved.
    """
    manifest_path = metrics_dir / "all_algorithms_benchmark_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False

    records = manifest.get("source_files")
    if not isinstance(records, list) or not records:
        return False

    expected_algorithms = manifest.get("source_algorithm_count")
    metric_records = [
        record for record in records
        if isinstance(record, dict) and record.get("kind") == "metrics"
    ]
    try:
        if expected_algorithms is not None and len(metric_records) != int(expected_algorithms):
            return False
    except (TypeError, ValueError):
        return False
    if not metric_records:
        return False

    # Verify metrics, family-comparison and CV-trial inputs, not just metric rows.
    # All three contribute to the consolidated notebook-09 dashboard exports.
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            return False
        filename = record.get("file")
        expected_hash = record.get("sha256")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or not isinstance(expected_hash, str)
            or len(expected_hash) != 64
        ):
            return False
        try:
            int(expected_hash, 16)
        except ValueError:
            return False
        if filename in seen:
            return False
        seen.add(filename)
        source_path = metrics_dir / filename
        try:
            actual_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        except OSError:
            return False
        if actual_hash != expected_hash:
            return False

    return True


def load_benchmark_metrics(metrics_dir: str | Path) -> tuple[pd.DataFrame, str]:
    """Prefer the canonical notebook-09 export, then current per-model exports."""
    directory = Path(metrics_dir)
    if not directory.is_dir():
        return pd.DataFrame(), "no benchmark metrics found"

    canonical = directory / "all_algorithms_metrics.csv"
    excluded = {"all_algorithms_metrics.csv", "all_model_metrics.csv"}
    per_model_files = [
        path for path in sorted(directory.glob("*_metrics.csv"))
        if path.name.lower() not in excluded
    ]
    latest_per_model_mtime = 0
    for path in per_model_files:
        if not path.is_file():
            continue
        per_model_frame = _exclude_smoke_rows(_exclude_legacy_snapshot_rows(_read_metrics(path)))
        if per_model_frame is not None and not per_model_frame.empty:
            latest_per_model_mtime = max(latest_per_model_mtime, path.stat().st_mtime_ns)
    if canonical.is_file():
        frame = _exclude_legacy_snapshot_rows(_read_metrics(canonical))
        frame = _exclude_smoke_rows(frame)
        # The consolidated export is current only if no per-model result was
        # written after it (e.g. a user reran one algorithm notebook).
        manifest_matches = _canonical_export_matches_source_manifest(directory)
        if frame is not None and (
            manifest_matches
            or canonical.stat().st_mtime_ns >= latest_per_model_mtime
        ):
            return frame, "current consolidated notebook export"

    frames = []
    for path in per_model_files:
        frame = _read_metrics(path)
        if frame is None or frame.empty:
            continue

        # Older per-notebook exports omit consolidated identifiers and run
        # metadata. Recover these fields from the adjacent model card when it
        # exists, so a valid fallback remains usable after a Git clone.
        algorithm_id = path.name.removesuffix("_metrics.csv")
        card_path = directory / f"{algorithm_id}_model_card.json"
        card: dict = {}
        try:
            card_value = json.loads(card_path.read_text(encoding="utf-8"))
            if isinstance(card_value, dict):
                card = card_value
        except (OSError, UnicodeError, json.JSONDecodeError):
            card = {}

        if "algorithm_id" not in frame.columns:
            frame["algorithm_id"] = algorithm_id
        else:
            ids = frame["algorithm_id"].astype("string").str.strip()
            frame["algorithm_id"] = ids.mask(ids.isna() | ids.eq(""), algorithm_id)

        fallback_mode = str(card.get("run_mode", "")).strip().lower()
        if "run_mode" in frame.columns:
            modes = frame["run_mode"].astype("string").str.strip()
            if fallback_mode:
                frame["run_mode"] = modes.mask(modes.isna() | modes.eq(""), fallback_mode)
        elif fallback_mode:
            frame["run_mode"] = fallback_mode

        if "benchmark_eligible" not in frame.columns and "run_mode" in frame.columns:
            frame["benchmark_eligible"] = (
                frame["run_mode"].astype(str).str.casefold().eq("full")
            )
        elif "benchmark_eligible" in frame.columns and "run_mode" in frame.columns:
            missing_eligibility = frame["benchmark_eligible"].isna()
            frame.loc[missing_eligibility, "benchmark_eligible"] = (
                frame.loc[missing_eligibility, "run_mode"]
                .astype(str).str.casefold().eq("full")
            )

        if "quality_status" not in frame.columns and "benchmark_eligible" in frame.columns:
            frame["quality_status"] = [
                "eligible · per-algorithm fallback" if str(value).casefold() in {"true", "1"}
                else "unverified"
                for value in frame["benchmark_eligible"]
            ]
        if "source_file" not in frame.columns:
            frame["source_file"] = path.name

        frame = _exclude_smoke_rows(_exclude_legacy_snapshot_rows(frame))
        if frame is None or frame.empty:
            continue
        frames.append(frame)
    if frames:
        return pd.concat(frames, ignore_index=True, sort=False), "per-algorithm metrics exports"

    return pd.DataFrame(), "no benchmark metrics found"

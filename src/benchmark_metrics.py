"""Load the newest available benchmark metrics without preferring stale snapshots."""
from __future__ import annotations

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
        if frame is not None and canonical.stat().st_mtime_ns >= latest_per_model_mtime:
            return frame, "current consolidated notebook export"

    frames = []
    for path in per_model_files:
        frame = _read_metrics(path)
        if frame is not None:
            frame = _exclude_smoke_rows(frame)
            if frame is None or frame.empty:
                continue
            if "source_file" not in frame.columns:
                frame["source_file"] = path.name
            frames.append(frame)
    if frames:
        return pd.concat(frames, ignore_index=True, sort=False), "per-algorithm metrics exports"

    return pd.DataFrame(), "no benchmark metrics found"

"""Lightweight versioned Parquet feature store with JSON manifest tracking."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from filelock import FileLock

DEFAULT_STORE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "feature_store"
MANIFEST_NAME = "manifest.json"


def _manifest_path(store_dir: Path) -> Path:
    return store_dir / MANIFEST_NAME


def get_manifest(store_dir: str | Path = DEFAULT_STORE_DIR) -> dict[str, Any]:
    """Read feature store manifest or return empty structure if not found."""
    path = _manifest_path(Path(store_dir))
    if not path.is_file():
        return {"current_version": None, "versions": {}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_manifest(manifest: dict[str, Any], store_dir: Path) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=store_dir, suffix=".tmp", delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            json.dump(manifest, handle, indent=2)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(_manifest_path(store_dir))
    finally:
        temp.unlink(missing_ok=True)


def write_new_version(
    df: pd.DataFrame,
    description: str,
    store_dir: str | Path = DEFAULT_STORE_DIR,
) -> int:
    """Persist feature DataFrame as a new versioned Parquet file without overwriting old versions."""
    base_dir = Path(store_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    lockfile = base_dir.with_name(f".{base_dir.name}.lock")
    with FileLock(lockfile, timeout=60):
        manifest = get_manifest(base_dir)
        next_v = max(map(int, manifest["versions"]), default=0) + 1
        filepath = base_dir / f"features_v{next_v}.parquet"
        while filepath.exists():
            next_v += 1
            filepath = base_dir / f"features_v{next_v}.parquet"

        with tempfile.NamedTemporaryFile(dir=base_dir, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
        try:
            df.to_parquet(temp, index=False)
            temp.replace(filepath)
            manifest["current_version"] = next_v
            manifest["versions"][str(next_v)] = {
                "filename": filepath.name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "description": description,
                "n_rows": len(df),
                "n_columns": len(df.columns),
                "columns": list(df.columns),
            }
            _save_manifest(manifest, base_dir)
        finally:
            temp.unlink(missing_ok=True)

    return next_v


def get_current_features(store_dir: str | Path = DEFAULT_STORE_DIR) -> pd.DataFrame:
    """Load current active feature version from the store."""
    base_dir = Path(store_dir)
    manifest = get_manifest(base_dir)
    curr_v = manifest.get("current_version")
    if curr_v is None:
        raise FileNotFoundError(f"No feature versions registered in store at {base_dir}")
    return get_version(curr_v, base_dir)


def get_version(version_num: int, store_dir: str | Path = DEFAULT_STORE_DIR) -> pd.DataFrame:
    """Load a specific historical feature version by version number."""
    base_dir = Path(store_dir)
    manifest = get_manifest(base_dir)
    v_info = manifest.get("versions", {}).get(str(version_num))
    if not v_info:
        raise FileNotFoundError(f"Version {version_num} not found in manifest at {base_dir}")
    filepath = base_dir / v_info["filename"]
    return pd.read_parquet(filepath)


def list_versions(store_dir: str | Path = DEFAULT_STORE_DIR) -> dict[str, Any]:
    """Return dictionary of all registered feature versions and metadata."""
    return get_manifest(Path(store_dir)).get("versions", {})

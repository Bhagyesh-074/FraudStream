"""Shared MLflow configuration for CLI, Airflow and serving."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "fraudstream-xgboost"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def project_artifact(uri: str) -> Path | None:
    """Resolve local experiment artifacts across the project bind mount."""
    if "://" in uri and not uri.startswith("file://"):
        return None
    local = uri.removeprefix("file:").replace(chr(92), "/")
    _, marker, relative = local.partition("/mlruns/")
    if marker:
        path = (PROJECT_ROOT / "mlruns" / relative).resolve()
        if path.is_relative_to(PROJECT_ROOT / "mlruns") and path.exists():
            return path
    return None

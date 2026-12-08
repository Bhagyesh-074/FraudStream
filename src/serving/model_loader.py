"""Model and threshold loading for FraudStream serving."""

import json
import logging
import math
import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient
import xgboost as xgb

from src.features.feature_logic import FEATURE_COLUMNS
from src.tracking import PROJECT_ROOT, MODEL_NAME, project_artifact, tracking_uri as _get_mlflow_uri

DEFAULT_MODEL_DIR = Path(os.environ.get("FRAUDSTREAM_MODEL_DIR") or PROJECT_ROOT / "models")

logger = logging.getLogger(__name__)

# Track active model source globally for observability (/health endpoint)
_active_model_source: str = "unknown"


def get_active_model_source() -> str:
    """Return the active model source ('registry' or 'local_fallback')."""
    return _active_model_source


def load_registry_version(client: MlflowClient, version) -> xgb.XGBClassifier:
    artifact_uri = client.get_model_version_download_uri(version.name, version.version)
    local_artifact = project_artifact(artifact_uri)
    model = mlflow.xgboost.load_model(
        str(local_artifact) if local_artifact else f"models:/{version.name}/{version.version}"
    )
    validate_feature_schema(model)
    return model


def validate_feature_schema(model: xgb.XGBClassifier) -> None:
    if model.get_booster().feature_names != FEATURE_COLUMNS:
        raise ValueError("Model feature schema does not match the serving feature order.")


def _validate_threshold(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Decision threshold must be finite and between 0 and 1.")
    return value


def publish_fallback(model, threshold: float, version: str, model_dir=DEFAULT_MODEL_DIR):
    """Atomically replace the local Production bundle with one complete JSON artifact."""
    validate_feature_schema(model)
    model.get_booster().set_attr(
        fraudstream_threshold=str(_validate_threshold(threshold)),
        fraudstream_version=str(version),
    )
    directory = Path(model_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".json", delete=False) as temp:
        path = Path(temp.name)
    try:
        model.save_model(path)
        path.replace(directory / "production.json")
    finally:
        path.unlink(missing_ok=True)


def load_serving_bundle(**kwargs):
    model = load_model(**kwargs)
    value = model.get_booster().attr("fraudstream_threshold")
    if value is None:
        directory = kwargs.get("model_dir", DEFAULT_MODEL_DIR)
        value = load_threshold_config(directory)["optimal_threshold"]
    validate_feature_schema(model)
    return model, _validate_threshold(value)


def load_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    prefer_registry: bool = True,
    model_name: str = MODEL_NAME,
    tracking_uri: str | None = None,
) -> xgb.XGBClassifier:
    """Load XGBoost model.

    Attempts to load the 'Production' model from MLflow Model Registry first.
    If registry is unavailable or has no Production model, falls back to local file
    artifact with an explicit warning (never silent fallback).
    """
    global _active_model_source

    custom_dir_specified = Path(model_dir).resolve() != DEFAULT_MODEL_DIR.resolve()

    if prefer_registry and not custom_dir_specified:
        uri = tracking_uri or _get_mlflow_uri()
        try:
            client = MlflowClient(tracking_uri=uri)
            prod_versions = [
                mv for mv in client.search_model_versions(f"name='{model_name}'")
                if mv.current_stage == "Production"
            ]
            if prod_versions:
                mlflow.set_tracking_uri(uri)
                if len(prod_versions) != 1:
                    raise ValueError("Registry must have exactly one Production version.")
                version = prod_versions[0]
                model = load_registry_version(client, version)
                threshold = model.get_booster().attr("fraudstream_threshold")
                if threshold is None:
                    threshold = client.get_run(version.run_id).data.metrics["optimal_threshold"]
                model.get_booster().set_attr(
                    fraudstream_threshold=str(_validate_threshold(threshold)),
                    fraudstream_version=str(version.version),
                )
                model.set_params(n_jobs=1)
                _active_model_source = "registry"
                logger.info(
                    "Successfully loaded Production model from MLflow Registry: %s (version %s)",
                    model_name,
                    prod_versions[0].version,
                )
                return model
            else:
                reason = f"No version of model '{model_name}' currently in 'Production' stage"
        except Exception as e:
            reason = f"Registry lookup failed: {e}"

        # If we reached here, registry was preferred but unavailable or had no production model
        warning_msg = (
            f"[WARNING] MLflow Registry fallback triggered: {reason}. "
            f"Falling back to local file artifact in '{model_dir}'."
        )
        logger.warning(warning_msg)
        print(warning_msg)

    # Local fallback path
    model_path = Path(model_dir) / "production.json"
    if not model_path.is_file():
        model_path = Path(model_dir) / "xgboost_baseline.json"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run training pipeline first."
        )
    model = xgb.XGBClassifier(n_jobs=1)
    model.load_model(str(model_path))
    model.set_params(n_jobs=1)
    _active_model_source = "local_fallback"
    return model


def load_threshold_config(model_dir: str | Path = DEFAULT_MODEL_DIR) -> dict:
    """Load threshold config from JSON. Fails fast if file missing."""
    config_path = Path(model_dir) / "threshold_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Threshold config not found: {config_path}. Run training pipeline first."
        )
    with open(config_path) as f:
        config = json.load(f)
    if "optimal_threshold" not in config:
        raise ValueError("threshold_config.json missing 'optimal_threshold' key")
    return config

"""Model training and evaluation pipeline for FraudStream."""

import os
import sys
import tempfile
import math
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
from filelock import FileLock
import xgboost as xgb

from src.eda.profiling import load_dataset
from src.features.feature_logic import FEATURE_COLUMNS
from src.serving.model_loader import (
    DEFAULT_MODEL_DIR,
    load_registry_version,
    publish_fallback,
    validate_feature_schema,
)
from src.tracking import MODEL_NAME, PROJECT_ROOT, project_artifact, tracking_uri as _get_mlflow_uri
from src.eda.cost_matrix import CostMatrix
from src.pipeline.features import (
    build_feature_matrix,
    time_based_split,
    compute_scale_pos_weight,
)
from src.pipeline.evaluate import (
    compute_metrics,
    confusion_at_threshold,
    find_cost_optimal_threshold,
    slice_evaluation,
    bootstrap_auc_pr_comparison,
    format_bootstrap_report,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def evaluate_and_gate_candidate(
    candidate_version: str | int,
    candidate_auc_pr: float,
    client: MlflowClient,
    model_name: str = "fraudstream-xgboost",
    min_improvement: float = 1e-4,
    production_auc_pr: float | None = None,
) -> dict:
    """Compare candidate model against current Production model.

    Promotes candidate to Production only if candidate AUC-PR is strictly superior
    by at least min_improvement (default: 1e-4), protecting against floating-point
    jitter and retraining noise. Archives previous Production model upon promotion.
    """
    prod_versions = [
        mv for mv in client.search_model_versions(f"name='{model_name}'")
        if mv.current_stage == "Production"
    ]

    if not prod_versions:
        # Initial cold-start deployment: promote directly to Production
        client.transition_model_version_stage(
            name=model_name,
            version=str(candidate_version),
            stage="Production",
        )
        print(
            f"[PROMOTION] Initial deployment: Model version {candidate_version} "
            f"promoted to Production (AUC-PR: {candidate_auc_pr:.6f})."
        )
        return {
            "action": "promoted",
            "reason": "initial_deployment",
            "promoted_version": str(candidate_version),
            "candidate_auc_pr": candidate_auc_pr,
            "previous_production_version": None,
            "previous_production_auc_pr": None,
            "min_improvement": min_improvement,
        }

    current_prod = prod_versions[0]
    current_prod_auc_pr = production_auc_pr
    if current_prod_auc_pr is None:
        metric = client.get_run(current_prod.run_id).data.metrics.get("auc_pr")
        current_prod_auc_pr = float(current_prod.tags["auc_pr"]) if metric is None else metric

    if candidate_auc_pr > (current_prod_auc_pr + min_improvement):
        client.transition_model_version_stage(
            name=model_name,
            version=str(candidate_version),
            stage="Production",
            archive_existing_versions=True,
        )
        print(
            f"[PROMOTION] Candidate v{candidate_version} (AUC-PR: {candidate_auc_pr:.6f}) "
            f"strictly beat Production v{current_prod.version} (AUC-PR: {current_prod_auc_pr:.6f}) "
            f"by margin >= {min_improvement:.1e}. "
            f"v{candidate_version} promoted to Production; v{current_prod.version} moved to Archived."
        )
        return {
            "action": "promoted",
            "reason": "strictly_superior",
            "promoted_version": str(candidate_version),
            "candidate_auc_pr": candidate_auc_pr,
            "previous_production_version": str(current_prod.version),
            "previous_production_auc_pr": current_prod_auc_pr,
            "min_improvement": min_improvement,
        }
    else:
        print(
            f"[GATE REJECTED] Candidate v{candidate_version} (AUC-PR: {candidate_auc_pr:.6f}) "
            f"did not beat Production v{current_prod.version} (AUC-PR: {current_prod_auc_pr:.6f}) "
            f"by required margin >= {min_improvement:.1e}. "
            f"Candidate remains in Staging."
        )
        return {
            "action": "rejected",
            "reason": "not_strictly_superior",
            "promoted_version": None,
            "candidate_auc_pr": candidate_auc_pr,
            "current_production_version": str(current_prod.version),
            "current_production_auc_pr": current_prod_auc_pr,
            "min_improvement": min_improvement,
        }


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
    experiment_name: str = "fraudstream-phase2",
    run_name: str = "xgboost-baseline",
) -> xgb.XGBClassifier:
    """Train XGBoost model with class-imbalance weighting."""
    mlflow.set_tracking_uri(_get_mlflow_uri())
    mlflow.set_experiment(experiment_name)

    params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": scale_pos_weight,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": -1,
    }

    model = xgb.XGBClassifier(**params)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_param("n_train_samples", len(X_train))
        mlflow.log_param("n_train_fraud", int((y_train == 1).sum()))
        mlflow.log_param("n_train_legit", int((y_train == 0).sum()))
        mlflow.log_param("n_features", X_train.shape[1])

        model.fit(X_train, y_train)
        mlflow.xgboost.log_model(model, "model")

    return model


def train_autoencoder(
    X_train_legit: pd.DataFrame,
    encoding_dim: int = 14,
    epochs: int = 50,
    batch_size: int = 256,
    experiment_name: str = "fraudstream-phase2",
    run_name: str = "autoencoder",
):
    """Train Keras autoencoder strictly on legitimate (Class=0) training transactions."""
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        print("  TensorFlow not installed. Autoencoder training skipped.")
        return None

    keras.utils.set_random_seed(42)

    mlflow.set_tracking_uri(_get_mlflow_uri())
    mlflow.set_experiment(experiment_name)

    input_dim = X_train_legit.shape[1]
    X_np = X_train_legit.values.astype(np.float32)

    encoder_input = keras.Input(shape=(input_dim,))
    encoded = keras.layers.Dense(encoding_dim, activation="relu")(encoder_input)
    decoded = keras.layers.Dense(input_dim, activation="linear")(encoded)
    autoencoder = keras.Model(encoder_input, decoded)
    autoencoder.compile(optimizer="adam", loss="mse")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "architecture": f"{input_dim}-{encoding_dim}-{input_dim}",
            "encoding_dim": encoding_dim,
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "adam",
            "loss": "mse",
            "n_train_legit_samples": len(X_train_legit),
            "trained_on": "Class=0 from TRAIN split ONLY",
        })

        history = autoencoder.fit(
            X_np, X_np,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            shuffle=True,
            verbose=0,
        )

        final_loss = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])
        mlflow.log_metric("final_train_loss", final_loss)
        mlflow.log_metric("final_val_loss", final_val_loss)

    return autoencoder


def compute_reconstruction_error(
    autoencoder,
    X: pd.DataFrame,
) -> np.ndarray:
    """Compute per-sample reconstruction MSE as anomaly score."""
    if autoencoder is None:
        return np.zeros(len(X), dtype=np.float32)
    X_np = X.values.astype(np.float32)
    X_reconstructed = autoencoder.predict(X_np, verbose=0)
    mse = np.mean((X_np - X_reconstructed) ** 2, axis=1)
    return mse


def train_ensemble_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    recon_error_train: np.ndarray,
    scale_pos_weight: float,
    experiment_name: str = "fraudstream-phase2",
    run_name: str = "xgboost-ensemble",
) -> xgb.XGBClassifier:
    """Train XGBoost with autoencoder reconstruction error as a 31st feature."""
    mlflow.set_tracking_uri(_get_mlflow_uri())
    mlflow.set_experiment(experiment_name)

    X_augmented = X_train.copy()
    X_augmented["recon_error"] = recon_error_train

    params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": scale_pos_weight,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": -1,
    }

    model = xgb.XGBClassifier(**params)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_param("n_features", X_augmented.shape[1])
        mlflow.log_param("includes_recon_error", True)
        mlflow.log_param("n_train_samples", len(X_train))

        model.fit(X_augmented, y_train)
        mlflow.xgboost.log_model(model, "model")

    return model


def gate_registered_candidate(version: str, run_id: str) -> dict:
    """Serialize promotions and fallback publication across local CLI and Airflow runs."""
    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(DEFAULT_MODEL_DIR / ".promotion.lock", timeout=120):
        return _gate_registered_candidate(version, run_id)


def _gate_registered_candidate(version: str, run_id: str) -> dict:
    """Validate provenance and compare both models on the candidate holdout."""
    uri = _get_mlflow_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    candidate = client.get_model_version(MODEL_NAME, version)
    if candidate.run_id != run_id or candidate.current_stage not in {"Staging", "Production"}:
        raise ValueError("Candidate run ID or registry stage does not match.")
    run = client.get_run(run_id)
    auc_pr = run.data.metrics["auc_pr"]
    threshold = run.data.metrics["optimal_threshold"]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (auc_pr, threshold)):
        raise ValueError("Candidate metrics must be finite and between 0 and 1.")
    model = load_registry_version(client, candidate)
    if candidate.current_stage == "Production":
        publish_fallback(model, threshold, version)
        return {"action": "promoted", "reason": "already_production", "promoted_version": version}

    champions = [v for v in client.search_model_versions(f"name='{MODEL_NAME}'")
                 if v.current_stage == "Production"]
    if len(champions) > 1:
        raise ValueError("Registry has multiple Production versions.")
    champion_auc_pr = None
    if champions:
        path = project_artifact(run.info.artifact_uri)
        evaluation = pd.read_parquet(
            path / "evaluation.parquet" if path else client.download_artifacts(run_id, "evaluation.parquet")
        )
        champion = load_registry_version(client, champions[0])
        scores = champion.predict_proba(evaluation[FEATURE_COLUMNS])[:, 1]
        champion_auc_pr = compute_metrics(evaluation["Class"], scores)["auc_pr"]

    result = evaluate_and_gate_candidate(
        version, auc_pr, client, production_auc_pr=champion_auc_pr
    )
    if result["action"] == "promoted":
        publish_fallback(model, threshold, version)
    return result


def run_training_pipeline(
    auto_gate: bool = True, dataset: pd.DataFrame | None = None, *, compare_ensemble: bool = False
) -> dict:
    """Fit on the earliest 70%, tune on the next 10%, and evaluate on the final 20%."""
    df = load_dataset() if dataset is None else dataset
    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Training data must have a binary Class label on every row.")
    development, test_df = time_based_split(df, train_fraction=0.80)
    train_df, validation_df = time_based_split(development, train_fraction=0.875)
    if any(frame["Class"].nunique() != 2 for frame in (train_df, validation_df, test_df)):
        raise ValueError("Each chronological split requires both legitimate and fraud labels.")

    X_train, y_train = build_feature_matrix(train_df)
    X_val, y_val = build_feature_matrix(validation_df)
    X_test, y_test = build_feature_matrix(test_df)
    weight = compute_scale_pos_weight(y_train)
    cost_matrix = CostMatrix().calibrate_from_data(train_df)

    # Separate artifact roots for native Windows and Linux runs sharing the local database.
    experiment = f"fraudstream-candidates-{sys.platform}"
    uri = _get_mlflow_uri()
    if uri.startswith("sqlite:///"):
        client = MlflowClient(tracking_uri=uri)
        if client.get_experiment_by_name(experiment) is None:
            # Keep Linux and Windows artifact paths rooted in the same mounted project.
            artifact_root = (PROJECT_ROOT / "mlruns" / experiment).as_uri()
            try:
                client.create_experiment(experiment, artifact_location=artifact_root)
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
    model = train_xgboost(X_train, y_train, weight, experiment_name=experiment)
    validate_feature_schema(model)
    validation_scores = model.predict_proba(X_val)[:, 1]
    if compare_ensemble:
        legit = X_train.loc[y_train == 0]
        autoencoder = train_autoencoder(legit, experiment_name=experiment)
        if autoencoder is not None:
            errors = compute_reconstruction_error(autoencoder, X_train)
            ensemble = train_ensemble_xgboost(X_train, y_train, errors, weight, experiment_name=experiment)
            augmented = X_val.assign(recon_error=compute_reconstruction_error(autoencoder, X_val))
            comparison = bootstrap_auc_pr_comparison(
                y_val, validation_scores, ensemble.predict_proba(augmented)[:, 1]
            )
            print(format_bootstrap_report(comparison))

    threshold = find_cost_optimal_threshold(y_val, validation_scores, cost_matrix)["optimal_threshold"]
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, probabilities)
    operating_point = confusion_at_threshold(y_test, probabilities, threshold, cost_matrix)
    slices = slice_evaluation(
        test_df.assign(hour_of_day=X_test["hour_of_day"]), probabilities, threshold, cost_matrix
    )
    model.get_booster().set_attr(fraudstream_threshold=str(threshold))

    mlflow.set_tracking_uri(_get_mlflow_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="evaluation-xgboost") as run:
        run_id = run.info.run_id
        mlflow.log_metrics({
            **metrics,
            "optimal_threshold": threshold,
            "test_business_cost": operating_point["total_cost"],
            "recall_at_optimal": operating_point["recall"],
            "precision_at_optimal": operating_point["precision"],
        })
        mlflow.log_params({"cost_fn": cost_matrix.fn_cost, "cost_fp": cost_matrix.fp_cost})
        mlflow.log_dict(slices, "test_slices.json")
        with tempfile.TemporaryDirectory() as tmp:
            reference_path = Path(tmp) / "reference.parquet"
            evaluation_path = Path(tmp) / "evaluation.parquet"
            X_train.sample(n=min(len(X_train), 5000), random_state=42).to_parquet(reference_path, index=False)
            X_test.assign(Class=y_test).to_parquet(evaluation_path, index=False)
            mlflow.log_artifact(str(reference_path))
            mlflow.log_artifact(str(evaluation_path))
        model_info = mlflow.xgboost.log_model(model, "model")

    candidate = mlflow.register_model(model_info.model_uri, MODEL_NAME)
    version = str(candidate.version)
    client = MlflowClient(tracking_uri=_get_mlflow_uri())
    client.transition_model_version_stage(name=MODEL_NAME, version=version, stage="Staging")
    gate = gate_registered_candidate(version, run_id) if auto_gate else None
    print(f"Candidate v{version}: threshold={threshold:.4f}, test metrics={metrics}, gate={gate}")
    return {"candidate_version": version, "auc_pr": metrics["auc_pr"], "run_id": run_id, "gate_result": gate}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train and evaluate a FraudStream candidate.")
    parser.add_argument("--compare-ensemble", action="store_true")
    args = parser.parse_args()
    run_training_pipeline(compare_ensemble=args.compare_ensemble)

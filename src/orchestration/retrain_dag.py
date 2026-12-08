"""FraudStream Airflow Orchestration DAG: Drift-Triggered & Scheduled Retraining.

Workflow:
1. check_drift_task: Evaluates incoming feature distributions against baseline via Evidently.
2. branch_task: Short-circuits DAG to skip_retrain if no drift AND off-schedule.
3. retrain_model_task: Retrains candidate model using training pipeline.
4. evaluate_and_gate_task: Calls evaluate_and_gate_candidate() to enforce promotion rules.
5. log_outcome_task: Emits final governance and registry telemetry.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os

import pandas as pd
from mlflow.tracking import MlflowClient
import logging
from pathlib import Path
from typing import Any

from src.monitoring.drift_detector import (
    detect_feature_drift,
    load_reference_features,
)
from src.pipeline.train import (
    evaluate_and_gate_candidate,
    gate_registered_candidate,
)

from src.features.feature_logic import FEATURE_COLUMNS, compute_features
from src.eda.profiling import load_dataset
from src.pipeline.features import time_based_split
from src.streaming.raw_consumer import DEFAULT_RAW_ZONE
from src.tracking import MODEL_NAME, PROJECT_ROOT, project_artifact, tracking_uri

logger = logging.getLogger(__name__)


def production_reference():
    client = MlflowClient(tracking_uri=tracking_uri())
    versions = [v for v in client.search_model_versions(f"name='{MODEL_NAME}'")
                if v.current_stage == "Production"]
    if len(versions) > 1:
        raise ValueError("Registry has multiple Production versions.")
    if versions:
        run_id = versions[0].run_id
        artifact_uri = client.get_run(run_id).info.artifact_uri
        local = project_artifact(artifact_uri)
        if local and (local / "reference.parquet").is_file():
            return pd.read_parquet(local / "reference.parquet")
        if not local and any(item.path == "reference.parquet" for item in client.list_artifacts(run_id)):
            return pd.read_parquet(client.download_artifacts(run_id, "reference.parquet"))
        if str(versions[0].version) != "1":
            raise ValueError("Production model has no drift reference.")
    # The original champion predates registry reference artifacts.
    try:
        return load_reference_features(sample_size=5000)
    except FileNotFoundError:
        baseline, _ = time_based_split(load_dataset())
        return compute_features(baseline.sample(n=min(len(baseline), 5000), random_state=42))


def recent_raw_window(end: datetime):
    start = end - timedelta(days=7)
    frames = []
    remaining = 10_000
    for path in sorted(DEFAULT_RAW_ZONE.glob("date=*/hour=*/*.parquet"), reverse=True):
        hour = datetime.fromisoformat(
            f"{path.parent.parent.name[5:]}T{path.parent.name[5:]}:00:00+00:00"
        )
        if hour > end or hour + timedelta(hours=1) <= start:
            continue
        frame = pd.read_parquet(path).tail(remaining)
        frames.append(frame)
        remaining -= len(frame)
        if remaining == 0:
            break
    if not frames:
        return pd.DataFrame()
    recent = pd.concat(frames, ignore_index=True)
    if "event_id" in recent:
        recent = recent[recent["event_id"].isna() | ~recent["event_id"].duplicated()]
    return recent.head(5000)



def decide_branch(drift_detected: bool, is_scheduled_cadence: bool = False) -> str:
    """Determine downstream DAG branch based on drift alarm or scheduled retrain cadence.

    Short-circuits retraining when distributions are stable and not on cadence.
    """
    if drift_detected or is_scheduled_cadence:
        logger.info(
            "Branching to retrain_model_task (drift_detected=%s, is_scheduled=%s)",
            drift_detected,
            is_scheduled_cadence,
        )
        return "retrain_model_task"

    logger.info("Branching to skip_retrain_task: Feature distributions are stable.")
    return "skip_retrain_task"


def execute_drift_check(
    reference_path: Path | str | None = None,
    current_data_path: Path | str | None = None,
    html_report_path: Path | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Airflow task callable: runs Evidently drift detection."""
    conf = getattr(kwargs.get("dag_run"), "conf", None) or {}
    synthetic = os.getenv("DRIFT_TRIGGER_TEST") == "1" or conf.get("synthetic_drift")
    if current_data_path:
        current = pd.read_parquet(current_data_path)
    elif synthetic:
        current = None
    else:
        run_type = getattr(kwargs.get("dag_run"), "run_type", None)
        cutoff = kwargs.get("data_interval_end") if run_type == "scheduled" else None
        current = recent_raw_window(cutoff or datetime.now(timezone.utc))

    if current is not None and len(current) < 100:
        result = {"status": "insufficient_data", "drift_detected": False, "rows": len(current)}
        if kwargs.get("ti"):
            kwargs["ti"].xcom_push(key="drift_detected", value=False)
        logger.info("Insufficient recent transactions for drift detection: %s", len(current))
        return result

    ref_df = (load_reference_features(path=reference_path, sample_size=5000)
              if reference_path else production_reference())
    if synthetic:
        from src.monitoring.drift_detector import generate_synthetic_drift
        cur_df = generate_synthetic_drift(ref_df, amount_log_shift=3.0, v_mean_shift=2.0)
    elif set(FEATURE_COLUMNS).issubset(current.columns):
        cur_df = current[FEATURE_COLUMNS]
    else:
        cur_df = compute_features(current)

    if len(cur_df) > 5000:
        cur_df = cur_df.sample(n=5000, random_state=123)
    drift_result = detect_feature_drift(
        ref_df, cur_df, html_report_path=html_report_path or PROJECT_ROOT / "reports/data_drift_report.html",
    )

    logger.info(
        "Drift check complete: detected=%s, share=%.2f%% (%d/%d features)",
        drift_result["drift_detected"],
        drift_result["drift_share"] * 100,
        drift_result["drifted_features_count"],
        drift_result["total_features_count"],
    )

    ti = kwargs.get("ti")
    if ti:
        ti.xcom_push(key="drift_detected", value=drift_result["drift_detected"])
        ti.xcom_push(key="drift_share", value=drift_result["drift_share"])
        ti.xcom_push(key="drift_summary", value=drift_result)

    return drift_result


def execute_branching(**kwargs: Any) -> str:
    """Airflow BranchPythonOperator callable: reads XCom and selects next task."""
    ti = kwargs.get("ti")
    drift_detected = False
    if ti:
        drift_detected = bool(ti.xcom_pull(task_ids="check_drift_task", key="drift_detected"))

    # Airflow manual run or scheduled run check
    dag_run = kwargs.get("dag_run")
    is_scheduled = False
    if dag_run and getattr(dag_run, "run_type", None) == "scheduled":
        is_scheduled = True

    path = labeled_dataset_path(**kwargs)
    if path is None:
        logger.info("Skipping retraining because no labeled dataset was supplied.")
        return "skip_retrain_task"
    return decide_branch(drift_detected=drift_detected, is_scheduled_cadence=is_scheduled)


def execute_gate_evaluation(
    candidate_version: str | int,
    candidate_auc_pr: float,
    client: Any,
    model_name: str = "fraudstream-xgboost",
    min_improvement: float = 1e-4,
) -> dict[str, Any]:
    """Execute model promotion evaluation directly delegating to evaluate_and_gate_candidate()."""
    return evaluate_and_gate_candidate(
        candidate_version=candidate_version,
        candidate_auc_pr=candidate_auc_pr,
        client=client,
        model_name=model_name,
        min_improvement=min_improvement,
    )


def labeled_dataset_path(**kwargs) -> Path | None:
    conf = getattr(kwargs.get("dag_run"), "conf", None) or {}
    value = conf.get("labeled_data_path") or os.getenv("FRAUDSTREAM_LABELED_DATA")
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def execute_retrain_task(**kwargs: Any) -> dict[str, Any]:
    from src.pipeline.train import run_training_pipeline

    path = labeled_dataset_path(**kwargs)
    if path is None:
        raise ValueError("Retraining requires an explicit labeled dataset.")
    data = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "event_id" in data:
        data = data[data["event_id"].isna() | ~data["event_id"].duplicated()]
    return run_training_pipeline(auto_gate=False, dataset=data)


def execute_gate_task(**kwargs: Any) -> dict[str, Any]:
    ti = kwargs.get("ti")
    candidate = ti.xcom_pull(task_ids="retrain_model_task") if ti else None
    if not candidate or not candidate.get("candidate_version") or not candidate.get("run_id"):
        raise ValueError("The retraining task did not return candidate provenance.")
    return gate_registered_candidate(candidate["candidate_version"], candidate["run_id"])


def execute_log_outcome_task(**kwargs: Any) -> None:
    """Airflow task callable: logs final outcome to stdout and monitoring sinks."""
    ti = kwargs.get("ti")
    gate_result = {}
    candidate_version = None
    if ti:
        gate_result = ti.xcom_pull(task_ids="evaluate_and_gate_task") or {}
        candidate_version = (ti.xcom_pull(task_ids="retrain_model_task") or {}).get("candidate_version")

    action = gate_result.get("action", "unknown").upper()
    reason = gate_result.get("reason", "n/a")
    print(f"\n=======================================================")
    print(f"[AIRFLOW RETRAINING COMPLETE] Outcome: {action} ({reason})")
    print(f"Details: {gate_result}")
    print(f"=======================================================\n")

    # Tag MLflow Model Registry version with retraining decision
    try:
        client = MlflowClient(tracking_uri=tracking_uri())
        if candidate_version:
            client.set_model_version_tag("fraudstream-xgboost", str(candidate_version), "retraining_outcome", action)
            client.set_model_version_tag("fraudstream-xgboost", str(candidate_version), "gate_reason", str(reason))
    except Exception as e:
        logger.warning("Could not set MLflow tags: %s", e)


# Airflow DAG definition (conditionally instantiated when Airflow is present)
try:
    from airflow import DAG
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator, PythonOperator

    default_args = {
        "owner": "fraudstream",
        "depends_on_past": False,
        "start_date": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "email_on_failure": False,
        "retries": 1,
    }

    dag = DAG(
        dag_id="fraudstream_retrain_dag",
        default_args=default_args,
        description="Drift-triggered and scheduled retraining with registry promotion gating",
        schedule="@weekly",
        catchup=False,
        max_active_runs=1,
        tags=["mlops", "fraud-detection", "retraining"],
    )

    with dag:
        check_drift_task = PythonOperator(
            task_id="check_drift_task",
            python_callable=execute_drift_check,
        )

        branch_task = BranchPythonOperator(
            task_id="branch_task",
            python_callable=execute_branching,
        )

        retrain_model_task = PythonOperator(
            task_id="retrain_model_task",
            python_callable=execute_retrain_task,
        )

        evaluate_and_gate_task = PythonOperator(
            task_id="evaluate_and_gate_task",
            python_callable=execute_gate_task,
        )

        log_outcome_task = PythonOperator(
            task_id="log_outcome_task",
            python_callable=execute_log_outcome_task,
        )

        skip_retrain_task = EmptyOperator(
            task_id="skip_retrain_task",
        )

        # DAG dependency topology
        check_drift_task >> branch_task
        branch_task >> retrain_model_task >> evaluate_and_gate_task >> log_outcome_task
        branch_task >> skip_retrain_task

except ImportError:
    # Airflow not installed in host execution environment; tasks remain testable as standalone functions
    dag = None

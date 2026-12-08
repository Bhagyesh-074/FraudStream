# FraudStream

Real-time credit card fraud detection system featuring Kafka event streaming, low-latency XGBoost scoring (<10ms), partitioned Parquet data lake ingestion, Evidently drift detection, and automated Airflow retraining with MLflow Model Registry promotion gating.

---

## Architecture Overview

```mermaid
flowchart TD
    Data[Kaggle Credit Card Transactions] --> Producer[Kafka Producer]
    Producer -->|Topic: transactions-raw| Broker[Apache Kafka Broker :9092]
    
    Broker -->|Consumer Group: raw-consumer| RawSink[Parquet Raw Zone<br/>date=YYYY-MM-DD/hour=HH/]
    Broker -->|Consumer Group: scoring-group| Scorer[Real-Time Scoring Engine<br/>Shared Feature Logic + XGBoost]
    
    Scorer -->|Topic: transactions-scored| ScoredTopic[Kafka Topic: transactions-scored]
    Scorer --> API[FastAPI Telemetry Service :8000<br/>/health, /stats, /recent]
    
    RawSink --> DriftDetector[KS test and Evidently report]
    RegistryReference[Production reference features] --> DriftDetector
    LabeledData[New labeled dataset] --> Retrain
    
    DriftDetector --> Airflow[Apache Airflow DAG :8080]
    Airflow -->|Drift or schedule with labels| Retrain[Train candidate model]
    Retrain --> Gate{Promotion Gate<br/>AUC-PR > Prod + 1e-4}
    Gate -->|Pass| MLflowProd[MLflow Registry :Production]
    Gate -->|Fail / Tie| MLflowStaging[MLflow Registry :Staging]
```

---

## Historical Baseline Results

| Parameter / Metric | Value | Description |
|---|---|---|
| **Dataset Size** | 284,807 records | Kaggle Credit Card Fraud dataset (492 frauds, 0.172% prevalence) |
| **Hold-out Test Size** | 56,962 records | Chronological 20% hold-out split containing 75 fraud cases |
| **Model Champion** | XGBoost | Trained with `scale_pos_weight=545.39` on training split |
| **Test AUC-PR** | `0.7996` | Area Under the Precision-Recall Curve |
| **Test AUC-ROC** | `0.985340` | Area Under the Receiver Operating Characteristic Curve |
| **Decision Threshold** | `0.0310` | Calibrated against cost matrix ($122.21 FN cost vs. $10.00 FP friction) |
| **Test Recall @ 0.031** | `81.33%` | 61 of 75 fraudulent transactions caught |
| **Test Precision @ 0.031** | `56.48%` | 61 true positives, 47 false positives |
| **Expected Cost @ 0.031** | `$2,180.96` | 8.82% lower estimated cost than threshold 0.50 ($2,392.02) |
| **Scoring Latency (p50)** | `7.17 ms` | Feature transform and XGBoost prediction, based on a historical local run |
| **Scoring Latency (p95)** | `8.21 ms` | Historical local scoring measurement |
| **Promotion Delta ($\epsilon$)** | `1e-4` (0.0001) | Minimum AUC-PR improvement required to promote over active champion |
| **Key Drift Anchors** | `V17, V14, V12, V10, V16` | Top discriminating features monitored for distribution shifts |

---

## Prerequisites

- **Python**: 3.12+
- **Docker & Docker Compose** (for Kafka, Postgres, and Airflow)
- **Dataset**: `creditcard.csv` (~150MB) from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## Setup

### 1. Clone & Python Environment
```bash
git clone https://github.com/Bhagyesh-074/FraudStream.git
cd FraudStream
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows:
.\venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Dataset Setup
Download `creditcard.csv` from Kaggle and place it inside the `data/` folder:
```
data/
  creditcard.csv
```
*(Verify integrity with `dvc status` or pull tracked artifacts via `dvc pull` if configured).*

### 3. Start Infrastructure
Start the Kafka broker, PostgreSQL metadata database, and Airflow orchestrator:
```bash
docker compose up -d
```
Verify running containers:
```bash
docker compose ps
```

---

## Running the Components

### 1. Train and evaluate a candidate

The command splits the data chronologically into training (70%), threshold validation (10%), and final evaluation (20%). It logs the model, threshold, reference features and evaluation window to MLflow. The gate compares the candidate and champion on the same evaluation window. Only successful promotion publishes the local serving bundle at `models/production.json`.

```bash
python -m src.pipeline.train
```

Use `--compare-ensemble` to compare the autoencoder ensemble on the validation split. The 30-feature XGBoost model is the deployable candidate. The table above describes the original saved baseline, whose threshold was tuned on its evaluation split.

### 2. Stream Transactions to Kafka
Replays transactions in chronological order to the `transactions-raw` topic:
```bash
# Stream continuously with 10ms delay between messages
python -m src.streaming.producer --delay 0.01

# Or replay a specific batch (e.g. 5,000 transactions)
python -m src.streaming.producer --limit 5000 --delay 0.005
```

### 3. Ingest Raw Transactions to Parquet Lake
In a separate terminal, run the raw consumer to partition incoming transactions into time-stamped Parquet files (`data/raw_zone/date=YYYY-MM-DD/hour=HH/`):
```bash
python -m src.streaming.raw_consumer --batch-size 500
```

### 4. Start scoring and telemetry

```bash
python -m src.serving.api
```

The API starts the Kafka scoring worker and loads the model with its versioned decision threshold. `uvicorn src.serving.api:app --port 8000` uses the same startup path. `/health` returns HTTP 503 while the worker is starting or unavailable.

Both consumers commit offsets after their output is acknowledged or written. Output records include a source `event_id` for deduplication after a replay. Invalid messages go to `transactions-raw-raw-invalid` or `transactions-raw-scoring-invalid`. Latency percentiles cover the most recent 10,000 scores and exclude Kafka delivery and commits.

#### Endpoints & Sample Responses
- **Health Check** (`GET /health`):
  ```bash
  curl http://localhost:8000/health
  ```
  ```json
  {
    "status": "healthy",
    "model_loaded": true,
    "threshold": 0.031,
    "model_source": "registry"
  }
  ```
- **Throughput & Latency Stats** (`GET /stats`):
  ```bash
  curl http://localhost:8000/stats
  ```
  ```json
  {
    "total_scored": 12500,
    "total_flagged": 21,
    "flag_rate": 0.00168,
    "latency_ms": {
      "mean": 7.34,
      "p50": 7.17,
      "p95": 8.21,
      "p99": 11.45,
      "min": 4.82,
      "max": 18.90
    },
    "uptime_seconds": 128.4
  }
  ```
- **Recent Scored Events** (`GET /recent?n=3`):
  ```bash
  curl http://localhost:8000/recent?n=3
  ```

### 5. Drift monitoring and retraining

```bash
python -m src.monitoring.drift_detector
```

The detector uses up to 5,000 recent raw-zone records from the last seven days and compares them with the deployed model's training reference. Windows with fewer than 100 records report insufficient data. It writes `reports/data_drift_report.html` when the comparison runs. Use `--current-data` to compare a specific Parquet file.

Airflow runs weekly and retrains only when a labeled dataset is configured and the run is scheduled or detects drift. Supply a CSV or Parquet file with the transaction fields and binary `Class` labels using `FRAUDSTREAM_LABELED_DATA` or the `labeled_data_path` DAG-run option. Relative paths resolve inside the project. Synthetic drift can be enabled with `"synthetic_drift": true` in DAG-run configuration.

```bash
docker compose exec airflow-webserver airflow dags test fraudstream_retrain_dag 2026-12-08
```

The Airflow UI is at [localhost:8080](http://localhost:8080) with the local development login `admin/admin`. Training, Airflow, and scoring default to the same project `mlflow.db`. If you configure `MLFLOW_TRACKING_URI`, set the same tracking and artifact access configuration in each process.

---

## Test Suite

Run the full automated test suite (135 tests covering EDA, feature logic, streaming, scoring, model registry gating, and drift monitoring):
```bash
pytest tests/ -v
```

---

## Service Endpoints & Ports

| Service | Port | Description |
|---|---|---|
| **FastAPI Telemetry** | `8000` | Real-time health, statistics, and prediction ring buffer |
| **Apache Airflow Web UI** | `8080` | Pipeline orchestration UI (`airflow` / `airflow`) |
| **Apache Kafka** | `9092` | Event broker (`transactions-raw`, `transactions-scored`) |
| **PostgreSQL** | `5432` | Metadata store for Airflow |
| **MLflow Tracking** | Embedded | Local SQLite tracking store (`sqlite:///mlflow.db`) |

---

## Project Structure

```
FraudStream/
├── docker-compose.yml          # Kafka, Postgres, Airflow services
├── Dockerfile.airflow          # Custom Airflow image with ML dependencies
├── requirements.txt            # Python dependencies
├── models/
│   ├── xgboost_baseline.json   # Active champion XGBoost model
│   └── threshold_config.json   # Cost-calibrated threshold configuration
├── data/
│   ├── creditcard.csv          # Raw transaction data (gitignored / DVC tracked)
│   ├── feature_store/          # Versioned Parquet feature tables
│   └── raw_zone/               # Partitioned Parquet data lake
├── reports/
│   └── data_drift_report.html  # Evidently visual drift diagnostic report
├── src/
│   ├── eda/                    # Exploratory analysis, imbalance, and cost matrix
│   ├── pipeline/               # Training pipeline, evaluation, and registry gating
│   ├── features/               # Shared feature engineering & feature store
│   ├── streaming/              # Kafka replay producer and raw lake consumer
│   ├── serving/                # Real-time scoring consumer and FastAPI service
│   ├── monitoring/             # Unsupervised drift detection with Evidently
│   └── orchestration/          # Airflow retraining DAG definitions
└── tests/                      # 135 unit and integration tests
```

---

## License

MIT License.

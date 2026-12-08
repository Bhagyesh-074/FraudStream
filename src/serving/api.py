"""FastAPI observability and scoring worker lifecycle."""

import argparse
from contextlib import asynccontextmanager
import os
import threading

import uvicorn
from fastapi import FastAPI, Query, Response

from src.serving.model_loader import get_active_model_source, load_serving_bundle
from src.serving.scoring_consumer import ScoringStats, run_scoring_consumer


def create_app(bootstrap_servers=None, idle_timeout=None, max_messages=None):
    stats = ScoringStats()
    ready = threading.Event()
    threshold = None
    worker = None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal threshold, stats, worker
        model, threshold = load_serving_bundle()
        stats = ScoringStats()
        stop = threading.Event()
        worker = threading.Thread(
            target=run_scoring_consumer,
            kwargs={
                "model": model,
                "threshold": threshold,
                "stats": stats,
                "bootstrap_servers": bootstrap_servers or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
                "input_topic": os.getenv("FRAUDSTREAM_INPUT_TOPIC", "transactions-raw"),
                "output_topic": os.getenv("FRAUDSTREAM_OUTPUT_TOPIC", "transactions-scored"),
                "group_id": os.getenv("FRAUDSTREAM_SCORING_GROUP", "fraudstream-scoring-group"),
                "idle_timeout": idle_timeout,
                "max_messages": max_messages,
                "stop_event": stop,
                "ready_event": ready,
            },
            daemon=True,
        )
        worker.start()
        try:
            yield
        finally:
            ready.clear()
            stop.set()
            worker.join(timeout=15)
            threshold = None

    app = FastAPI(title="FraudStream Scoring Service", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health(response: Response):
        healthy = threshold is not None and ready.is_set() and worker is not None and worker.is_alive()
        if not healthy:
            response.status_code = 503
        return {
            "status": "healthy" if healthy else "not_ready",
            "model_loaded": threshold is not None,
            "threshold": threshold,
            "model_source": get_active_model_source(),
        }

    @app.get("/stats")
    def scoring_stats():
        return stats.snapshot()

    @app.get("/recent")
    def recent(n: int = Query(default=20, ge=1, le=100)):
        return stats.get_recent(n)

    return app


app = create_app()


def start_service(host="0.0.0.0", port=8000, bootstrap_servers=None, idle_timeout=None, max_messages=None):
    uvicorn.run(create_app(bootstrap_servers, idle_timeout, max_messages), host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FraudStream scoring service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bootstrap")
    parser.add_argument("--idle-timeout", type=float)
    parser.add_argument("--max-messages", type=int)
    args = parser.parse_args()
    start_service(args.host, args.port, args.bootstrap, args.idle_timeout, args.max_messages)

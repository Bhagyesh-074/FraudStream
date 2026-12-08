"""Kafka raw consumer writing immutable transaction micro-batches to Parquet."""

import argparse
import os
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from confluent_kafka import Consumer, Producer, KafkaError, TopicPartition

from src.features.feature_logic import REQUIRED_RAW_COLUMNS
from src.streaming.delivery import commit_offsets, decode_record, event_id, quarantine

DEFAULT_TOPIC = "transactions-raw"
DEFAULT_GROUP_ID = "fraudstream-raw-consumer-group"
DEFAULT_BOOTSTRAP = "localhost:9092"
DEFAULT_RAW_ZONE = Path(__file__).resolve().parent.parent.parent / "data" / "raw_zone"


def create_consumer(
    bootstrap_servers: str = DEFAULT_BOOTSTRAP,
    group_id: str = DEFAULT_GROUP_ID,
    auto_offset_reset: str = "earliest",
) -> Consumer:
    """Create confluent_kafka Consumer instance."""
    return Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": auto_offset_reset,
        "enable.auto.commit": False,
    })


def get_partition_dir(base_dir: Path, wall_clock_dt: datetime) -> Path:
    """Compute partition directory using ingestion wall-clock date and hour."""
    date_str = wall_clock_dt.strftime("%Y-%m-%d")
    hour_str = wall_clock_dt.strftime("%H")
    partition_dir = base_dir / f"date={date_str}" / f"hour={hour_str}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    return partition_dir


def flush_batch_to_parquet(buffer: list[dict[str, Any]], base_dir: Path) -> Path | None:
    """Flush in-memory record buffer to partitioned Parquet file without transformation."""
    if not buffer:
        return None

    now = datetime.now(timezone.utc)
    target_dir = get_partition_dir(base_dir, now)
    batch_filename = f"batch_{int(now.timestamp() * 1000)}_{uuid.uuid4().hex[:8]}.parquet"
    filepath = target_dir / batch_filename

    columns = dict.fromkeys(key for record in buffer for key in record)
    table = pa.Table.from_pylist([{key: record.get(key) for key in columns} for record in buffer])
    temporary = filepath.with_suffix(".tmp")
    try:
        pq.write_table(table, temporary)
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        temporary.replace(filepath)
    finally:
        temporary.unlink(missing_ok=True)
    return filepath


def consume_to_raw_zone(
    topic: str = DEFAULT_TOPIC,
    bootstrap_servers: str = DEFAULT_BOOTSTRAP,
    group_id: str = DEFAULT_GROUP_ID,
    raw_zone_dir: str | Path = DEFAULT_RAW_ZONE,
    batch_size: int = 500,
    max_messages: int | None = None,
    poll_timeout: float = 1.0,
    idle_timeout: float | None = None,
) -> int:
    """Consume raw messages from Kafka and write immutable Parquet files."""
    base_dir = Path(raw_zone_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    consumer = create_consumer(bootstrap_servers, group_id)
    producer = Producer({"bootstrap.servers": bootstrap_servers, "enable.idempotence": True})
    buffer = []
    offsets = {}
    total_written = 0
    last_msg_time = time.monotonic()
    last_flush = last_msg_time

    def flush_pending():
        nonlocal total_written, last_flush
        if not offsets:
            return
        flush_batch_to_parquet(buffer, base_dir)
        commit_offsets(consumer, offsets=list(offsets.values()))
        total_written += len(buffer)
        buffer.clear()
        offsets.clear()
        last_flush = time.monotonic()

    def discard_lost(*_):
        buffer.clear()
        offsets.clear()

    # Flush records from a previous assignment before polling that partition again.
    consumer.subscribe([topic], on_revoke=lambda *_: flush_pending(), on_lost=discard_lost)

    try:
        while max_messages is None or total_written + len(buffer) < max_messages:
            if time.monotonic() - last_flush >= 5:
                flush_pending()
            msg = consumer.poll(poll_timeout)
            if msg is None:
                if idle_timeout and time.monotonic() - last_msg_time > idle_timeout:
                    break
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    print(f"[CONSUMER] Kafka error: {msg.error()}")
                continue
            last_msg_time = time.monotonic()
            try:
                record = decode_record(msg)
                if not set(REQUIRED_RAW_COLUMNS).issubset(record):
                    raise ValueError("Missing required transaction fields.")
                if record.keys() - {*REQUIRED_RAW_COLUMNS, "Class"}:
                    raise ValueError("Unexpected transaction fields.")
                if any(type(record[key]) not in (float, int) or not math.isfinite(record[key])
                       for key in REQUIRED_RAW_COLUMNS):
                    raise ValueError("Transaction fields must be finite numbers.")
                if record["Amount"] < 0 or record["Time"] < 0:
                    raise ValueError("Amount and Time must be nonnegative.")
                if record.get("Class") not in (None, 0, 1):
                    raise ValueError("Class must be 0, 1, or absent.")
            except (ValueError, UnicodeError, OverflowError) as error:
                quarantine(producer, msg, "raw", error)
            else:
                buffer.append({**record, "event_id": event_id(msg)})

            partition = (msg.topic(), msg.partition())
            offsets[partition] = TopicPartition(*partition, msg.offset() + 1)
            if len(buffer) >= batch_size:
                flush_pending()
        flush_pending()
    except KeyboardInterrupt:
        flush_pending()
    finally:
        # An error must leave uncommitted records available for replay.
        offsets.clear()
        consumer.close()

    return total_written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consume Kafka transactions to raw Parquet zone")
    parser.add_argument("--topic", type=str, default=DEFAULT_TOPIC, help="Kafka topic name")
    parser.add_argument("--bootstrap", type=str, default=DEFAULT_BOOTSTRAP, help="Bootstrap servers")
    parser.add_argument("--group-id", type=str, default=DEFAULT_GROUP_ID, help="Consumer group ID")
    parser.add_argument("--output", type=str, default=str(DEFAULT_RAW_ZONE), help="Output directory for raw zone")
    parser.add_argument("--batch-size", type=int, default=500, help="Micro-batch size for Parquet flush")
    parser.add_argument("--max-messages", type=int, default=None, help="Stop after consuming N messages")
    parser.add_argument("--idle-timeout", type=float, default=None, help="Stop if idle for N seconds")
    args = parser.parse_args()

    consume_to_raw_zone(
        topic=args.topic,
        bootstrap_servers=args.bootstrap,
        group_id=args.group_id,
        raw_zone_dir=args.output,
        batch_size=args.batch_size,
        max_messages=args.max_messages,
        idle_timeout=args.idle_timeout,
    )

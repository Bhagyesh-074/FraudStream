"""Kafka message identity, delivery acknowledgements and offset commits."""

import base64
import json

from confluent_kafka import KafkaException


def event_id(message) -> str:
    return f"{message.topic()}:{message.partition()}:{message.offset()}"


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def decode_record(message) -> dict:
    value = message.value()
    if value is None:
        raise ValueError("Unexpected Kafka tombstone.")
    record = json.loads(value, parse_constant=_invalid_constant)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object.")
    return record


def publish_confirmed(producer, topic, key, record):
    delivery = []
    producer.produce(
        topic, json.dumps(record, allow_nan=False).encode(), key=key,
        on_delivery=lambda error, _: delivery.append(error),
    )
    if producer.flush(10) or not delivery:
        raise TimeoutError(f"Kafka did not acknowledge delivery to {topic}.")
    if delivery[0] is not None:
        raise KafkaException(delivery[0])


def quarantine(producer, message, consumer_name, error):
    key = event_id(message)
    publish_confirmed(producer, f"{message.topic()}-{consumer_name}-invalid", key, {
        "event_id": key,
        "error": str(error),
        "payload_base64": base64.b64encode(message.value() or b"").decode("ascii"),
    })


def commit_offsets(consumer, **kwargs):
    for offset in consumer.commit(asynchronous=False, **kwargs):
        if offset.error is not None:
            raise KafkaException(offset.error)

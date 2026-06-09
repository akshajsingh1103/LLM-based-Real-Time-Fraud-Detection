"""
Kafka consumer that scores transactions and persists decisions.

Consumes from 'transactions' topic, calls the scoring service,
stores decisions in SQLite, and publishes suspicious cases to 'alerts'.

Usage:
    python -m streaming.consumer
"""

import json
import os
import sys
import time
from pathlib import Path

import httpx
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import NoBrokersAvailable
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from storage.db import init_db, save_decision

TRANSACTIONS_TOPIC = "transactions"
ALERTS_TOPIC = "alerts"


def create_consumer(bootstrap_servers: str, max_retries: int = 5) -> KafkaConsumer:
    """Create Kafka consumer with retry logic."""
    for attempt in range(1, max_retries + 1):
        try:
            consumer = KafkaConsumer(
                TRANSACTIONS_TOPIC,
                bootstrap_servers=bootstrap_servers,
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                group_id="fraud-scoring-group",
                auto_offset_reset="earliest",
                enable_auto_commit=True,
            )
            logger.info(f"Consumer connected to Kafka at {bootstrap_servers}")
            return consumer
        except NoBrokersAvailable:
            logger.warning(
                f"Kafka not available (attempt {attempt}/{max_retries}), "
                f"retrying in 5s..."
            )
            time.sleep(5)

    raise ConnectionError(f"Could not connect to Kafka after {max_retries} attempts")


def create_alert_producer(bootstrap_servers: str) -> KafkaProducer:
    """Create producer for the alerts topic."""
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def score_transaction(txn: dict, scoring_url: str) -> dict | None:
    """Call the scoring service API."""
    # Build the request payload (exclude metadata fields)
    feature_fields = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    payload = {k: txn.get(k, 0.0) for k in feature_fields}

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(f"{scoring_url}/score", json=payload)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as e:
        logger.error(f"Scoring failed for {txn.get('transaction_id')}: {e}")
        return None


def process_message(
    txn: dict,
    scoring_url: str,
    alert_producer: KafkaProducer,
):
    """Process a single transaction message."""
    txn_id = txn.get("transaction_id", "unknown")
    enqueue_time = txn.get("enqueue_time")

    # Score
    score_start = time.time()
    result = score_transaction(txn, scoring_url)
    score_time = time.time()

    if result is None:
        logger.warning(f"Skipping {txn_id} — scoring failed")
        return

    # Build feature dict for storage
    feature_fields = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    features = {k: txn.get(k, 0.0) for k in feature_fields}

    # Persist
    save_decision(
        transaction_id=txn_id,
        time_val=txn.get("Time", 0.0),
        amount=txn.get("Amount", 0.0),
        features=features,
        fraud_score=result["fraud_score"],
        decision=result["decision"],
        top_features=result.get("top_features", []),
        true_label=txn.get("true_label"),
        enqueue_time=str(enqueue_time) if enqueue_time else None,
        score_time=str(score_time),
    )

    # Latency logging
    if enqueue_time:
        e2e_latency = time.time() - enqueue_time
        score_latency = score_time - score_start
        logger.debug(
            f"{txn_id} | score={result['fraud_score']:.4f} | "
            f"decision={result['decision']} | "
            f"score_latency={score_latency*1000:.0f}ms | "
            f"e2e_latency={e2e_latency*1000:.0f}ms"
        )

    # Publish suspicious cases to alerts topic
    if result["decision"] in ("REVIEW", "BLOCK"):
        alert = {
            "transaction_id": txn_id,
            "fraud_score": result["fraud_score"],
            "decision": result["decision"],
            "top_features": result.get("top_features", []),
            "amount": txn.get("Amount", 0.0),
            "time_val": txn.get("Time", 0.0),
            "features": features,
            "true_label": txn.get("true_label"),
            "timestamp": time.time(),
        }
        alert_producer.send(ALERTS_TOPIC, value=alert)
        logger.info(
            f"ALERT: {txn_id} — {result['decision']} "
            f"(score={result['fraud_score']:.4f}, amount={txn.get('Amount', 0):.2f})"
        )


def main():
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
    scoring_url = os.getenv("SCORING_SERVICE_URL", "http://localhost:8000")

    logger.info("Initializing database...")
    init_db()

    logger.info("Connecting to Kafka...")
    consumer = create_consumer(bootstrap_servers)
    alert_producer = create_alert_producer(bootstrap_servers)

    processed = 0
    start_time = time.time()

    logger.info(
        f"Consumer started — listening on '{TRANSACTIONS_TOPIC}', "
        f"scoring via {scoring_url}"
    )

    try:
        for message in consumer:
            txn = message.value
            process_message(txn, scoring_url, alert_producer)

            processed += 1
            if processed % 100 == 0:
                elapsed = time.time() - start_time
                logger.info(
                    f"Processed {processed:,} transactions "
                    f"({processed/elapsed:.1f} TPS)"
                )
    except KeyboardInterrupt:
        logger.info("Consumer shutting down...")
    finally:
        consumer.close()
        alert_producer.close()
        elapsed = time.time() - start_time
        logger.info(f"Total processed: {processed:,} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()

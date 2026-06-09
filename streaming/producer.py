"""
Kafka producer that replays credit card transactions into a stream.

Reads the raw dataset and publishes each row as a JSON message
to the 'transactions' Kafka topic at a configurable TPS rate.

Usage:
    python -m streaming.producer
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TOPIC = "transactions"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"


def create_producer(bootstrap_servers: str, max_retries: int = 5) -> KafkaProducer:
    """Create Kafka producer with retry logic."""
    for attempt in range(1, max_retries + 1):
        try:
            producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks="all",
                retries=3,
            )
            logger.info(f"Connected to Kafka at {bootstrap_servers}")
            return producer
        except NoBrokersAvailable:
            logger.warning(
                f"Kafka not available (attempt {attempt}/{max_retries}), "
                f"retrying in 5s..."
            )
            time.sleep(5)

    raise ConnectionError(
        f"Could not connect to Kafka at {bootstrap_servers} after {max_retries} attempts"
    )


def replay_transactions(
    producer: KafkaProducer,
    df: pd.DataFrame,
    tps: int = 50,
    max_transactions: int | None = None,
):
    """
    Replay dataset transactions to Kafka at a controlled rate.

    Args:
        producer: Kafka producer instance
        df: DataFrame with transactions
        tps: Transactions per second
        max_transactions: Stop after N transactions (None = all)
    """
    interval = 1.0 / tps
    total = min(len(df), max_transactions) if max_transactions else len(df)

    logger.info(f"Replaying {total:,} transactions at {tps} TPS")
    logger.info(f"Estimated time: {total / tps:.0f} seconds")

    sent = 0
    start_time = time.time()

    for idx, row in df.iterrows():
        if max_transactions and sent >= max_transactions:
            break

        # Build message
        transaction = row.to_dict()
        transaction["transaction_id"] = f"txn-{uuid.uuid4().hex[:12]}"
        transaction["enqueue_time"] = time.time()

        # Preserve true label separately then remove from features
        true_label = transaction.pop("Class", None)
        transaction["true_label"] = true_label

        producer.send(TOPIC, value=transaction)
        sent += 1

        if sent % 500 == 0:
            elapsed = time.time() - start_time
            actual_tps = sent / elapsed if elapsed > 0 else 0
            logger.info(
                f"Sent {sent:,}/{total:,} "
                f"({sent/total*100:.1f}%) — "
                f"actual TPS: {actual_tps:.1f}"
            )

        time.sleep(interval)

    producer.flush()
    elapsed = time.time() - start_time
    logger.info(
        f"Replay complete: {sent:,} transactions in {elapsed:.1f}s "
        f"({sent/elapsed:.1f} TPS)"
    )


def main():
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
    tps = int(os.getenv("PRODUCER_TPS", "50"))
    max_txns = os.getenv("MAX_TRANSACTIONS")
    max_txns = int(max_txns) if max_txns else None

    if not DATA_PATH.exists():
        logger.error(f"Dataset not found at {DATA_PATH}")
        logger.error("Run: python scripts/download_dataset.py")
        sys.exit(1)

    logger.info(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded {len(df):,} transactions")

    # Shuffle to mix fraud/legit for a realistic stream
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    producer = create_producer(bootstrap_servers)
    try:
        replay_transactions(producer, df, tps=tps, max_transactions=max_txns)
    finally:
        producer.close()


if __name__ == "__main__":
    main()

"""
Generate case cards from historical transactions for RAG.

Creates text-based case cards prioritizing fraud examples
and a balanced sample of legitimate transactions for the vector store.

Usage:
    python -m rag.build_case_cards
"""

import json
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.serializer import serialize_transaction

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "case_cards.json"


def build_case_cards(
    max_fraud: int = 492,       # All fraud cases
    max_legit: int = 1000,      # Sample of legitimate
    random_state: int = 42,
) -> list[dict]:
    """
    Build case cards from the historical dataset.

    Prioritizes all fraud cases and samples a subset of legitimate ones
    to create a balanced case card collection.
    """
    if not DATA_PATH.exists():
        logger.error(f"Dataset not found at {DATA_PATH}")
        logger.error("Run: python scripts/download_dataset.py")
        sys.exit(1)

    logger.info(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    fraud_df = df[df["Class"] == 1]
    legit_df = df[df["Class"] == 0]

    logger.info(f"Fraud cases: {len(fraud_df)}, Legit cases: {len(legit_df)}")

    # Sample
    fraud_sample = fraud_df.head(max_fraud)
    legit_sample = legit_df.sample(
        n=min(max_legit, len(legit_df)),
        random_state=random_state,
    )

    combined = pd.concat([fraud_sample, legit_sample]).reset_index(drop=True)
    logger.info(f"Building {len(combined)} case cards...")

    case_cards = []
    for idx, row in combined.iterrows():
        features = {col: row[col] for col in df.columns if col != "Class"}
        label = int(row["Class"])

        card_text = serialize_transaction(
            features=features,
            label=label,
        )

        case_cards.append(
            {
                "id": f"case-{idx:06d}",
                "text": card_text,
                "label": label,
                "amount": float(row["Amount"]),
                "time_val": float(row["Time"]),
            }
        )

    logger.info(f"Built {len(case_cards)} case cards")
    return case_cards


def main():
    cards = build_case_cards()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(cards, f, indent=2)

    logger.info(f"Case cards saved to {OUTPUT_PATH}")

    # Summary
    fraud_cards = sum(1 for c in cards if c["label"] == 1)
    legit_cards = sum(1 for c in cards if c["label"] == 0)
    logger.info(f"  Fraud cards: {fraud_cards}")
    logger.info(f"  Legit cards: {legit_cards}")


if __name__ == "__main__":
    main()

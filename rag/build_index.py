"""
Build ChromaDB vector index for RAG retrieval.

Creates two collections:
- 'cases': Embedded historical transaction case cards
- 'patterns': Embedded fraud playbook documents

Uses sentence-transformers for embedding.

Usage:
    python -m rag.build_index
"""

import json
import os
import sys
from pathlib import Path

import chromadb
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CASE_CARDS_PATH = PROJECT_ROOT / "data" / "processed" / "case_cards.json"
PLAYBOOK_DIR = PROJECT_ROOT / "data" / "playbook"
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "data" / "chroma_db"))

# Embedding model — small, fast, good quality for short texts
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_chroma_client() -> chromadb.PersistentClient:
    """Create a persistent Chroma client."""
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    logger.info(f"Chroma client initialized at {CHROMA_DIR}")
    return client


def get_embedding_function():
    """Create sentence-transformer embedding function for Chroma."""
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


def build_cases_collection(
    client: chromadb.PersistentClient,
    embedding_fn,
    batch_size: int = 100,
):
    """Index case cards into the 'cases' collection."""
    if not CASE_CARDS_PATH.exists():
        logger.error(f"Case cards not found at {CASE_CARDS_PATH}")
        logger.error("Run: python -m rag.build_case_cards")
        return

    with open(CASE_CARDS_PATH) as f:
        cards = json.load(f)

    logger.info(f"Indexing {len(cards)} case cards...")

    # Delete and recreate collection
    try:
        client.delete_collection("cases")
    except ValueError:
        pass

    collection = client.get_or_create_collection(
        name="cases",
        embedding_function=embedding_fn,
        metadata={"description": "Historical transaction case cards"},
    )

    # Batch upsert
    for i in range(0, len(cards), batch_size):
        batch = cards[i : i + batch_size]
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "label": c["label"],
                    "amount": c["amount"],
                    "time_val": c["time_val"],
                }
                for c in batch
            ],
        )

    logger.info(f"Cases collection: {collection.count()} documents indexed")


def build_patterns_collection(
    client: chromadb.PersistentClient,
    embedding_fn,
):
    """Index fraud playbook documents into the 'patterns' collection."""
    if not PLAYBOOK_DIR.exists():
        logger.warning(f"Playbook directory not found at {PLAYBOOK_DIR}")
        return

    docs = []
    for filepath in sorted(PLAYBOOK_DIR.glob("*.md")):
        content = filepath.read_text(encoding="utf-8")
        docs.append(
            {
                "id": filepath.stem,
                "text": content,
                "filename": filepath.name,
            }
        )

    if not docs:
        logger.warning("No playbook documents found")
        return

    logger.info(f"Indexing {len(docs)} playbook documents...")

    # Delete and recreate collection
    try:
        client.delete_collection("patterns")
    except ValueError:
        pass

    collection = client.get_or_create_collection(
        name="patterns",
        embedding_function=embedding_fn,
        metadata={"description": "Fraud playbook pattern documents"},
    )

    collection.upsert(
        ids=[d["id"] for d in docs],
        documents=[d["text"] for d in docs],
        metadatas=[{"filename": d["filename"]} for d in docs],
    )

    logger.info(f"Patterns collection: {collection.count()} documents indexed")


def main():
    logger.info("=" * 60)
    logger.info("BUILDING RAG INDEX")
    logger.info("=" * 60)

    client = get_chroma_client()
    embedding_fn = get_embedding_function()

    build_cases_collection(client, embedding_fn)
    build_patterns_collection(client, embedding_fn)

    logger.info("=" * 60)
    logger.info("RAG INDEX BUILD COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

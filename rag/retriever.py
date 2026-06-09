"""
RAG retriever for similar cases and fraud patterns.

Queries ChromaDB to find:
- Similar historical case cards
- Relevant fraud playbook patterns

Usage:
    from rag.retriever import retrieve_similar_cases, retrieve_relevant_patterns
"""

import os
import sys
from pathlib import Path

import chromadb
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "data" / "chroma_db"))


def _get_client_and_embedding():
    """Get Chroma client and embedding function."""
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client, embedding_fn


def retrieve_similar_cases(
    query_text: str,
    top_k: int = 5,
    label_filter: int | None = None,
) -> list[dict]:
    """
    Retrieve similar historical case cards.

    Args:
        query_text: Text description of the current transaction
        top_k: Number of results to return
        label_filter: Filter by label (0=legit, 1=fraud, None=all)

    Returns:
        List of dicts with keys: id, text, metadata, distance
    """
    try:
        client, embedding_fn = _get_client_and_embedding()
        collection = client.get_collection(
            name="cases", embedding_function=embedding_fn
        )
    except (ValueError, Exception) as e:
        logger.warning(f"Cases collection not available: {e}")
        return []

    where_filter = None
    if label_filter is not None:
        where_filter = {"label": label_filter}

    results = collection.query(
        query_texts=[query_text],
        n_results=top_k,
        where=where_filter,
    )

    cases = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            cases.append(
                {
                    "id": results["ids"][0][i],
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else None,
                }
            )

    logger.debug(f"Retrieved {len(cases)} similar cases")
    return cases


def retrieve_relevant_patterns(
    query_text: str,
    top_k: int = 3,
) -> list[dict]:
    """
    Retrieve relevant fraud playbook patterns.

    Args:
        query_text: Text description of the current transaction
        top_k: Number of results to return

    Returns:
        List of dicts with keys: id, text, metadata, distance
    """
    try:
        client, embedding_fn = _get_client_and_embedding()
        collection = client.get_collection(
            name="patterns", embedding_function=embedding_fn
        )
    except (ValueError, Exception) as e:
        logger.warning(f"Patterns collection not available: {e}")
        return []

    results = collection.query(
        query_texts=[query_text],
        n_results=top_k,
    )

    patterns = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            patterns.append(
                {
                    "id": results["ids"][0][i],
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else None,
                }
            )

    logger.debug(f"Retrieved {len(patterns)} relevant patterns")
    return patterns

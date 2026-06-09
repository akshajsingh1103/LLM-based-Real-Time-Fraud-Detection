"""
Rule suggestion service using LLM.

Given suspicious and non-suspicious examples, asks the LLM to propose
a human-readable detection rule. Rules are NEVER auto-deployed.

Usage:
    from llm_service.suggest_rule import suggest_rule
"""

import sys
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_service.prompts import SUGGEST_RULE_PROMPT_TEMPLATE, SYSTEM_PROMPT
from llm_service.provider import get_provider
from rag.serializer import serialize_transaction


def suggest_rule(
    suspicious_examples: list[dict],
    non_suspicious_examples: list[dict],
    provider_name: str | None = None,
) -> str:
    """
    Ask LLM to suggest a detection rule from examples.

    Args:
        suspicious_examples: List of transaction feature dicts flagged as suspicious
        non_suspicious_examples: List of transaction feature dicts that are legitimate
        provider_name: LLM provider to use (default from env)

    Returns:
        LLM-generated rule suggestion text (NOT auto-deployed)
    """
    # Serialize examples
    suspicious_text = "\n\n".join(
        f"Example {i+1}:\n{serialize_transaction(ex)}"
        for i, ex in enumerate(suspicious_examples)
    )

    non_suspicious_text = "\n\n".join(
        f"Example {i+1}:\n{serialize_transaction(ex)}"
        for i, ex in enumerate(non_suspicious_examples)
    )

    prompt = SUGGEST_RULE_PROMPT_TEMPLATE.format(
        suspicious_examples=suspicious_text,
        non_suspicious_examples=non_suspicious_text,
    )

    provider = get_provider(provider_name)
    logger.info(f"Generating rule suggestion via {provider.name}...")

    response = provider.generate(
        prompt=prompt,
        system_message=SYSTEM_PROMPT,
        temperature=0.4,
        max_tokens=1500,
    )

    logger.info("Rule suggestion generated")
    return response

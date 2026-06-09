"""
LLM explanation service — FastAPI app.

Provides endpoints for:
- POST /explain  — Generate fraud explanation for a suspicious transaction
- POST /suggest_rule — Suggest a detection rule from examples
- POST /qa — Answer analyst questions about recent decisions
- GET  /health — Health check

Usage:
    uvicorn llm_service.explain:app --host 0.0.0.0 --port 8001
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_service.prompts import (
    EXPLANATION_PROMPT_TEMPLATE,
    QA_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
)
from llm_service.provider import get_provider
from llm_service.suggest_rule import suggest_rule
from rag.retriever import retrieve_relevant_patterns, retrieve_similar_cases
from rag.serializer import serialize_for_llm


# ── Schemas ──────────────────────────────────────────────────

class ExplainRequest(BaseModel):
    transaction_id: str
    fraud_score: float
    decision: str
    amount: float
    time_val: float
    features: dict = Field(default_factory=dict)
    top_features: list[dict] = Field(default_factory=list)


class ExplainResponse(BaseModel):
    transaction_id: str
    explanation: str
    similar_cases: list[dict] = Field(default_factory=list)
    patterns_used: list[str] = Field(default_factory=list)
    provider: str = ""


class SuggestRuleRequest(BaseModel):
    suspicious_examples: list[dict]
    non_suspicious_examples: list[dict]


class SuggestRuleResponse(BaseModel):
    rule_suggestion: str
    provider: str = ""


class QARequest(BaseModel):
    question: str


class QAResponse(BaseModel):
    answer: str
    provider: str = ""


# ── App ──────────────────────────────────────────────────────

app = FastAPI(
    title="Fraud Analysis Copilot — LLM Service",
    description="AI-powered explanations and analysis for fraud investigations",
    version="1.0.0",
)


@app.get("/health")
async def health():
    """Health check."""
    provider_name = os.getenv("LLM_PROVIDER", "groq")
    return {"status": "ok", "provider": provider_name}


@app.post("/explain", response_model=ExplainResponse)
async def explain(request: ExplainRequest):
    """
    Generate an AI explanation for a suspicious transaction.

    Retrieves similar historical cases and fraud patterns from the vector store,
    then asks the LLM to analyze the transaction and recommend an action.
    """
    try:
        # Serialize the transaction for LLM context
        transaction_summary = serialize_for_llm(
            features=request.features,
            fraud_score=request.fraud_score,
            decision=request.decision,
            top_features=request.top_features,
        )

        # Format top features text
        top_features_text = "\n".join(
            f"  - {f.get('feature', '?')}: importance={f.get('importance', 0):.4f}"
            for f in request.top_features[:5]
        ) or "  (no feature data available)"

        # Retrieve similar cases from Chroma
        query_text = transaction_summary
        similar_cases = retrieve_similar_cases(query_text, top_k=5)
        similar_cases_text = "\n\n".join(
            f"Case {i+1} (distance: {c.get('distance', 'N/A'):.3f}):\n{c['text']}"
            for i, c in enumerate(similar_cases)
        ) or "(No similar cases available — run: python -m rag.build_index)"

        # Retrieve relevant patterns
        patterns = retrieve_relevant_patterns(query_text, top_k=3)
        patterns_text = "\n\n---\n\n".join(
            f"Pattern: {p.get('id', 'unknown')}\n{p['text']}"
            for p in patterns
        ) or "(No playbook patterns available — run: python -m rag.build_index)"

        # Build prompt
        prompt = EXPLANATION_PROMPT_TEMPLATE.format(
            transaction_summary=transaction_summary,
            fraud_score=request.fraud_score,
            decision=request.decision,
            top_features_text=top_features_text,
            similar_cases_text=similar_cases_text,
            patterns_text=patterns_text,
        )

        # Call LLM
        provider = get_provider()
        logger.info(f"Generating explanation via {provider.name} for {request.transaction_id}")

        explanation = provider.generate(
            prompt=prompt,
            system_message=SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=1500,
        )

        return ExplainResponse(
            transaction_id=request.transaction_id,
            explanation=explanation,
            similar_cases=[
                {"id": c["id"], "distance": c.get("distance")}
                for c in similar_cases
            ],
            patterns_used=[p["id"] for p in patterns],
            provider=provider.name,
        )

    except Exception as e:
        logger.error(f"Explanation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@app.post("/suggest_rule", response_model=SuggestRuleResponse)
async def suggest_rule_endpoint(request: SuggestRuleRequest):
    """
    Suggest a fraud detection rule based on example transactions.
    Rule is NOT auto-deployed — for human review only.
    """
    try:
        if len(request.suspicious_examples) < 1:
            raise HTTPException(
                status_code=400,
                detail="At least 1 suspicious example required",
            )

        rule_text = suggest_rule(
            suspicious_examples=request.suspicious_examples,
            non_suspicious_examples=request.non_suspicious_examples,
        )

        provider_name = os.getenv("LLM_PROVIDER", "groq")
        return SuggestRuleResponse(
            rule_suggestion=rule_text,
            provider=provider_name,
        )

    except Exception as e:
        logger.error(f"Rule suggestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/qa", response_model=QAResponse)
async def analyst_qa(request: QARequest):
    """
    Answer an analyst question about recent fraud decisions.
    Retrieves context from the decision database.
    """
    try:
        from storage.db import get_recent_decisions, init_db

        init_db()

        # Get recent decisions as context
        recent = get_recent_decisions(limit=50)
        context_parts = []
        for d in recent[:20]:
            context_parts.append(
                f"- {d['transaction_id']}: score={d.get('fraud_score', 0):.4f}, "
                f"decision={d.get('decision', '?')}, amount=${d.get('amount', 0):.2f}"
            )
        context = "\n".join(context_parts) or "(No recent decisions available)"

        prompt = QA_PROMPT_TEMPLATE.format(
            context=context,
            question=request.question,
        )

        provider = get_provider()
        answer = provider.generate(
            prompt=prompt,
            system_message=SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=800,
        )

        return QAResponse(answer=answer, provider=provider.name)

    except Exception as e:
        logger.error(f"Q&A failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

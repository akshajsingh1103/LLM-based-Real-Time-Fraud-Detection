"""
LLM provider abstraction layer.

Supports swappable backends:
- Groq (default hosted, uses OpenAI-compatible API)
- OpenAI
- Ollama (local)

Usage:
    from llm_service.provider import get_provider
    provider = get_provider("groq")
    response = provider.generate("prompt", "system message")
"""

import os
from abc import ABC, abstractmethod

from loguru import logger


class LLMProvider(ABC):
    """Abstract base for LLM providers."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_message: str = "",
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a response from the LLM."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class GroqProvider(LLMProvider):
    """Groq API using OpenAI-compatible client."""

    def __init__(self):
        from openai import OpenAI

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
        logger.info(f"Groq provider initialized with model: {self.model}")

    @property
    def name(self) -> str:
        return "groq"

    def generate(
        self,
        prompt: str,
        system_message: str = "",
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


class OpenAIProvider(LLMProvider):
    """Standard OpenAI API."""

    def __init__(self):
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")

        self.client = OpenAI(api_key=api_key)
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        logger.info(f"OpenAI provider initialized with model: {self.model}")

    @property
    def name(self) -> str:
        return "openai"

    def generate(
        self,
        prompt: str,
        system_message: str = "",
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


class OllamaProvider(LLMProvider):
    """Ollama local API."""

    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("LLM_MODEL", "llama3.1")
        logger.info(f"Ollama provider initialized: {self.base_url}, model: {self.model}")

    @property
    def name(self) -> str:
        return "ollama"

    def generate(
        self,
        prompt: str,
        system_message: str = "",
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        import httpx

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_message,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json()["response"]


# ── Factory ──────────────────────────────────────────────────

_PROVIDERS = {
    "groq": GroqProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
}


def get_provider(name: str | None = None) -> LLMProvider:
    """
    Create and return an LLM provider instance.

    Args:
        name: Provider name ("groq", "openai", "ollama").
              Defaults to LLM_PROVIDER env var or "groq".
    """
    name = name or os.getenv("LLM_PROVIDER", "groq")
    name = name.lower().strip()

    if name not in _PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider: {name}. Available: {list(_PROVIDERS.keys())}"
        )

    return _PROVIDERS[name]()

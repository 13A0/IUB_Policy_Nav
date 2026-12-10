"""Thin helpers around the NRP managed LLM service.

Every lab in this course imports from here so that the endpoint, the key
handling and the default model live in exactly one place.

    from nrp_llm import chat, embed, client

The API is OpenAI-compatible, so anything you learn here transfers directly to
the OpenAI, Together, Groq or vLLM clients.

Endpoint : https://ellm.nrp-nautilus.io/v1
Token    : https://nrp.ai/llmtoken  ->  export NRP_API_KEY=...
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from dotenv import dotenv_values
from openai import OpenAI

BASE_URL = "https://ellm.nrp-nautilus.io/v1"

# Sensible defaults for coursework. Override per call when a lab asks you to.
CHAT_MODEL = "gpt-oss"              # fast, reliable, 131K context
EMBED_MODEL = "qwen3-embedding"     # embeddings only — never call it for chat


class MissingKey(RuntimeError):
    """Raised with instructions rather than a bare KeyError."""


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def _api_key() -> str:
    """Read the NRP token from the environment or the repository's local .env."""
    key = os.environ.get("NRP_API_KEY", "").strip()
    if not key:
        settings = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False)
        key = (settings.get("NRP_API_KEY") or settings.get("OPENAI_API_KEY") or "").strip()
    if not key:
        raise MissingKey(
            "Set NRP_API_KEY in the project .env file or in the hosting environment. "
            "Get an NRP token from https://nrp.ai/llmtoken/."
        )
    return key


# The OpenAI client defaults to a 600s timeout, so a slow or wedged endpoint
# looks exactly like a hung script for ten minutes. Fail in 60 instead.
TIMEOUT = 60.0
EMBED_BATCH_SIZE = 64


def client() -> OpenAI:
    """An OpenAI client pointed at NRP."""
    return OpenAI(api_key=_api_key(), base_url=BASE_URL, timeout=TIMEOUT)


def chat(prompt: str, *, system: str | None = None, model: str = CHAT_MODEL,
         temperature: float = 0.7, **kw) -> str:
    """One-shot prompt in, string out. The 90% case for these labs."""
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": prompt})
    resp = client().chat.completions.create(
        model=model, messages=messages, temperature=temperature, **kw)
    return resp.choices[0].message.content


def converse(messages: list[dict], *, model: str = CHAT_MODEL, **kw) -> str:
    """Full message list in, string out — use once you need multi-turn memory."""
    resp = client().chat.completions.create(model=model, messages=messages, **kw)
    return resp.choices[0].message.content


def embed(texts: str | Iterable[str], *, model: str = EMBED_MODEL) -> list[list[float]]:
    """Embed one string or many. Always returns a list of vectors."""
    inputs = [texts] if isinstance(texts, str) else list(texts)
    if not inputs:
        return []
    vectors = []
    api = client()
    for start in range(0, len(inputs), EMBED_BATCH_SIZE):
        batch = inputs[start:start + EMBED_BATCH_SIZE]
        response = api.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    return vectors


def models() -> list[str]:
    """Every model id this token may call."""
    return sorted(m.id for m in client().models.list().data)


if __name__ == "__main__":
    print("Models available to you:")
    for m in models():
        print("  -", m)
    print("\nSmoke test:", chat("Reply with exactly: ok", temperature=0))

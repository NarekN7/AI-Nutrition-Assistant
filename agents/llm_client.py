"""Chat completions: official OpenAI or any OpenAI-compatible `/v1` server (Ollama, vLLM, LM Studio, …)."""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

try:
    from agents import hf_local
except ImportError:
    hf_local = None  # type: ignore[assignment]


def use_hf_local() -> bool:
    if hf_local is None:
        return False
    return hf_local.use_hf_local()


def llm_backend() -> str:
    """Legacy flag; ``OPENAI_BASE_URL`` takes priority when set."""
    return (os.environ.get("LLM_BACKEND") or "openai").strip().lower()


def resolved_openai_base_url() -> str | None:
    """
    Base URL for the OpenAI-compatible chat API, including ``/v1`` suffix.

    Priority:
    1. ``OPENAI_BASE_URL`` if set (e.g. ``http://127.0.0.1:8000/v1`` for vLLM).
    2. Else if ``LLM_BACKEND=ollama``, ``OLLAMA_BASE_URL`` + ``/v1``.
    """
    if use_hf_local():
        return None
    raw = (os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if raw:
        if not raw.endswith("/v1"):
            return f"{raw}/v1"
        return raw
    if llm_backend() == "ollama":
        base = (os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        return f"{base}/v1"
    return None


def uses_openai_compatible_proxy() -> bool:
    """True when requests go to a self-hosted or third-party base URL (not default OpenAI)."""
    return resolved_openai_base_url() is not None


def use_response_format_json_object() -> bool:
    """``response_format: json_object`` is only sent to official OpenAI (default base)."""
    return not uses_openai_compatible_proxy()


def get_client() -> OpenAI:
    """Official OpenAI cloud, or local / remote OpenAI-compatible server."""
    if use_hf_local():
        raise RuntimeError(
            "USE_HF_LOCAL / Hugging Face mode is on: LLM calls use transformers on this machine, "
            "not the OpenAI HTTP client. Disable HF mode or use chat_json / chat_vision_json only."
        )
    base = resolved_openai_base_url()
    if base:
        key = (os.environ.get("OPENAI_API_KEY") or "").strip() or "not-needed"
        return OpenAI(api_key=key, base_url=base)
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set for OpenAI cloud. "
            "For local GPU, set OPENAI_BASE_URL (e.g. http://127.0.0.1:11434/v1 for Ollama) in .env "
            "or pick “Local GPU” in the Streamlit sidebar."
        )
    return OpenAI(api_key=key)


def text_model() -> str:
    return os.environ.get("OPENAI_TEXT_MODEL", "gpt-4o-mini")


def vision_model() -> str:
    return os.environ.get("OPENAI_VISION_MODEL", "gpt-4o-mini")


def chat_json(
    system: str,
    user: str,
    temperature: float = 0.2,
    model: str | None = None,
) -> dict[str, Any]:
    """Request JSON object from the model (parsed)."""
    if use_hf_local() and hf_local is not None:
        return hf_local.generate_chat_json(system, user, model, temperature)
    m = model or text_model()
    client = get_client()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    kwargs: dict[str, Any] = {"model": m, "temperature": temperature, "messages": messages}
    if use_response_format_json_object():
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content or "{}"
    return json.loads(content)


def chat_vision_json(
    system: str,
    user_text: str,
    image_bytes: bytes,
    mime: str = "image/jpeg",
    temperature: float = 0.2,
    model: str | None = None,
) -> dict[str, Any]:
    """Vision + JSON output."""
    if use_hf_local() and hf_local is not None:
        return hf_local.generate_vision_json(system, user_text, image_bytes, model, temperature)
    import base64

    m = model or vision_model()
    b64 = base64.standard_b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"
    client = get_client()
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    kwargs: dict[str, Any] = {"model": m, "temperature": temperature, "messages": messages}
    if use_response_format_json_object():
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content or "{}"
    return json.loads(content)


def chat_text(
    system: str,
    user: str,
    temperature: float = 0.3,
    model: str | None = None,
) -> str:
    if use_hf_local() and hf_local is not None:
        return hf_local.generate_chat_text(system, user, model, temperature)
    m = model or text_model()
    client = get_client()
    resp = client.chat.completions.create(
        model=m,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()

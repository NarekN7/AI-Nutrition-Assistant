"""LLM client routing (no network calls)."""

from __future__ import annotations

import os

import pytest


def test_get_client_openai_compat_url_ignores_missing_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BACKEND", "openai")
    from agents import llm_client

    c = llm_client.get_client()
    assert "9999" in str(c.base_url)


def test_openai_base_url_auto_appends_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("LLM_BACKEND", "openai")
    from agents import llm_client

    assert llm_client.resolved_openai_base_url() == "http://127.0.0.1:8000/v1"


def test_get_client_ollama_legacy_ignores_missing_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    from agents import llm_client

    c = llm_client.get_client()
    assert str(c.base_url).rstrip("/").endswith("/v1")


def test_get_client_openai_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from agents import llm_client

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        llm_client.get_client()


def test_get_client_raises_when_hf_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_HF_LOCAL", "1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    from agents import llm_client

    with pytest.raises(RuntimeError, match="Hugging Face"):
        llm_client.get_client()


def test_json_object_only_official_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_BACKEND", "openai")
    from agents import llm_client

    assert llm_client.use_response_format_json_object() is True

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    assert llm_client.use_response_format_json_object() is False

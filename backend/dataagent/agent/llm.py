from __future__ import annotations

from urllib.parse import urlparse

from ..config import settings


def llm_recipient() -> str:
    """Stable, non-secret identity of the endpoint currently configured to receive prompts."""
    base = (settings.llm_base_url or "").strip().rstrip("/")
    model = (settings.llm_model or "").strip()
    return f"{base}|{model}"


def is_external_endpoint() -> bool:
    """Loopback inference is local; any other endpoint is shown as an external receiver."""
    try:
        host = (urlparse(settings.llm_base_url).hostname or "").lower()
    except ValueError:
        return True
    return host not in {"127.0.0.1", "localhost", "::1"}


def get_llm():
    """Return a ChatOpenAI client, or None when no API key is configured."""
    if not settings.llm_api_key:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        streaming=True,
        stream_usage=True,
        timeout=120,
        max_retries=1,
    )

from __future__ import annotations

from ..config import settings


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

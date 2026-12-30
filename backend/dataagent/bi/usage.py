"""Unified, honest token accounting for local BI work and injected planners.

All counts produced here are *usage facts or explicitly labelled local
estimates*.  Character and ``tiktoken`` counts are never provider billing
data.  Only an explicit ``ProviderResult.usage`` supplied by a provider
adapter is recorded as actual provider-reported usage.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from typing import Any


USAGE_VERSION = "bi-usage/1"
SCHEMA_VERSION = "bi-spec/1"
SEMANTICS_VERSION = "bi-sem-1.0"

USAGE_TOP_KEYS = (
    "op",
    "llm_calls",
    "provider_attempts",
    "actual",
    "input_tokens",
    "output_tokens",
    "char_proxy",
    "tiktoken_proxy",
    "cache",
    "data_version",
    "spec_version",
    "semantics_version",
    "model",
    "recipient",
)

AUDIT_USAGE_KEYS = USAGE_TOP_KEYS + (
    "total_tokens",
    "usage_version",
    "usage_complete",
    "usage_reported_calls",
    "estimated",
    "provider_usage",
)


@dataclass(frozen=True)
class ProviderResult:
    """A provider adapter's output plus optional *reported* usage metadata."""

    output: Any
    usage: dict[str, Any] | None = None


def _char_proxy(input_text: str, output_text: str) -> dict[str, Any]:
    ip, op = len(input_text), len(output_text)
    return {
        "method": "characters",
        "input": ip,
        "output": op,
        "total": ip + op,
        "estimated": True,
        "is_provider_usage": False,
    }


@lru_cache(maxsize=1)
def _tiktoken_encoding() -> Any:
    """Load the local tokenizer once.  No network call is made here."""

    try:  # pragma: no cover - availability differs on developer machines
        import tiktoken  # type: ignore

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _tiktoken_counts(input_text: str, output_text: str) -> dict[str, Any]:
    enc = _tiktoken_encoding()
    if enc is None:
        return {
            "encoding": "cl100k_base",
            "available": False,
            "input": None,
            "output": None,
            "total": None,
            "estimated": True,
            "is_provider_usage": False,
        }
    try:
        ip = len(enc.encode(input_text, disallowed_special=()))
        op = len(enc.encode(output_text, disallowed_special=()))
    except Exception:
        return {
            "encoding": "cl100k_base",
            "available": False,
            "input": None,
            "output": None,
            "total": None,
            "estimated": True,
            "is_provider_usage": False,
        }
    return {
        "encoding": "cl100k_base",
        "available": True,
        "input": ip,
        "output": op,
        "total": ip + op,
        "estimated": True,
        "is_provider_usage": False,
    }


def zero_char_proxy() -> dict[str, Any]:
    return _char_proxy("", "")


def zero_tiktoken_proxy() -> dict[str, Any]:
    return {
        "encoding": "cl100k_base",
        "available": False,
        "input": 0,
        "output": 0,
        "total": 0,
        "estimated": True,
        "is_provider_usage": False,
    }


def _safe_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        try:
            return str(value)
        except Exception:
            return ""


def estimate_proxies(
    request_texts: list[str], output_texts: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return clearly labelled local estimates for a list of exchanges."""

    input_joined = "\n".join(request_texts)
    # Transport failures have no provider output; do not count join newlines
    # as if any output characters had been received.
    output_joined = "\n".join(text for text in output_texts if text)
    return _char_proxy(input_joined, output_joined), _tiktoken_counts(
        input_joined, output_joined
    )


def estimate_component_proxies(
    attempts: list[list[tuple[str, str]]],
) -> dict[str, Any]:
    """Per-attempt, per-component local estimates for a controlled chat input.

    ``attempts`` is a list of ``[(component_name, exact_text), ...]``.  Every
    value returned here is a local estimate over the exact text placed in the
    chat messages; none of it is provider-reported usage or billing data.
    """

    rendered: list[dict[str, Any]] = []
    total_chars: dict[str, int] = {}
    total_tiktoken: dict[str, int] = {}
    tiktoken_available = True
    for components in attempts:
        items: list[dict[str, Any]] = []
        for name, text in components:
            content = text if isinstance(text, str) else ""
            char_count = len(content)
            token_counts = _tiktoken_counts(content, "")
            if not token_counts.get("available"):
                tiktoken_available = False
            token_count = token_counts.get("input")
            items.append(
                {
                    "name": str(name),
                    "chars": char_count,
                    "tiktoken_cl100k": token_count,
                    "estimated": True,
                    "is_provider_usage": False,
                }
            )
            total_chars[name] = total_chars.get(name, 0) + char_count
            if isinstance(token_count, int):
                total_tiktoken[name] = total_tiktoken.get(name, 0) + token_count
        rendered.append(
            {
                "components": items,
                "char_total": sum(item["chars"] for item in items),
                "tiktoken_cl100k_total": (
                    sum(item["tiktoken_cl100k"] for item in items)
                    if all(isinstance(item["tiktoken_cl100k"], int) for item in items)
                    else None
                ),
            }
        )
    return {
        "proxy_version": "bi-input-components/1",
        "estimated": True,
        "is_provider_usage": False,
        "tokenizer": "tiktoken cl100k_base (local proxy, not provider billing)",
        "tiktoken_available": tiktoken_available,
        "attempts": rendered,
        "totals_by_component": {
            "chars": total_chars,
            "tiktoken_cl100k": (
                total_tiktoken if tiktoken_available else None
            ),
        },
    }


def _nonneg_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def normalize_reported_usage(raw: Any) -> dict[str, Any] | None:
    """Normalize provider/OpenAI-compatible usage keys without inventing data.

    Returns ``None`` when the provider did not report any numeric token field.
    The returned mapping always has ``reported_fields`` describing what was
    actually present so partial provider reports stay visibly partial.
    """

    if not isinstance(raw, dict):
        return None
    providers = ("input_tokens", "prompt_tokens", "output_tokens", "completion_tokens")
    inp = next(
        (_nonneg_int_or_none(raw.get(k)) for k in ("input_tokens", "prompt_tokens") if raw.get(k) is not None),
        None,
    )
    out = next(
        (_nonneg_int_or_none(raw.get(k)) for k in ("output_tokens", "completion_tokens") if raw.get(k) is not None),
        None,
    )
    inp = _nonneg_int_or_none(raw.get("input_tokens", raw.get("prompt_tokens")))
    out = _nonneg_int_or_none(raw.get("output_tokens", raw.get("completion_tokens")))
    total = _nonneg_int_or_none(raw.get("total_tokens"))
    fields: dict[str, int | None] = {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": total,
    }
    if total is None and inp is not None and out is not None:
        fields["total_tokens"] = inp + out
    if inp is None and out is None and total is None:
        return None
    return {
        "input_tokens": fields["input_tokens"],
        "output_tokens": fields["output_tokens"],
        "total_tokens": fields["total_tokens"],
        "usage_reported_fields": {
            "input_tokens": fields["input_tokens"] is not None,
            "output_tokens": fields["output_tokens"] is not None,
            "total_tokens": raw.get("total_tokens") is not None
            or (
                inp is not None
                and out is not None
                and fields["total_tokens"] == (inp or 0) + (out or 0)
            ),
        },
        "source": "provider_reported",
    }


def aggregate_reported(
    completed_usages: list[dict[str, Any] | None],
) -> dict[str, Any]:
    """Aggregate normalized usage for completed provider responses.

    Missing components remain ``None`` unless *all* completed responses
    reported that component.  This avoids presenting partial receipts as a
    complete total.
    """

    normalized = [normalize_reported_usage(x) for x in completed_usages]
    reported = [x for x in normalized if x is not None]
    actual = bool(reported)

    def total_if_all(key: str) -> int | None:
        if not actual or any(x is None or x.get(key) is None for x in normalized):
            return None
        return sum(int(x[key]) for x in normalized if x is not None)  # type: ignore[index]

    complete = bool(
        actual
        and normalized
        and all(
            x is not None
            and x.get("input_tokens") is not None
            and x.get("output_tokens") is not None
            and x.get("total_tokens") is not None
            for x in normalized
        )
    )
    return {
        "actual": actual,
        "input_tokens": total_if_all("input_tokens"),
        "output_tokens": total_if_all("output_tokens"),
        "total_tokens": total_if_all("total_tokens"),
        "usage_complete": complete,
        "usage_reported_calls": len(reported),
        "provider_usage": reported if actual else None,
    }


def make_usage(
    op: str,
    *,
    llm_calls: int = 0,
    provider_attempts: int = 0,
    actual: bool = False,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    char_proxy: dict[str, Any] | None = None,
    tiktoken_proxy: dict[str, Any] | None = None,
    cache: dict[str, Any] | None = None,
    data_version: str | None = None,
    spec_version: str = SCHEMA_VERSION,
    semantics_version: str = SEMANTICS_VERSION,
    model: str | None = None,
    recipient: str = "local:view",
    usage_complete: bool | None = None,
    usage_reported_calls: int | None = None,
    provider_usage: Any = None,
) -> dict[str, Any]:
    calls = max(0, int(llm_calls or 0))
    attempts = max(0, int(provider_attempts or 0))
    is_actual = bool(actual)
    if actual:
        inp = _nonneg_int_or_none(input_tokens)
        out = _nonneg_int_or_none(output_tokens)
        tot = _nonneg_int_or_none(total_tokens)
        if tot is None and inp is not None and out is not None:
            tot = inp + out
    else:
        inp = out = tot = None
        provider_usage = None
    if usage_complete is None:
        usage_complete = bool(
            is_actual
            and calls > 0
            and attempts == calls
            and inp is not None
            and out is not None
        )
    if usage_reported_calls is None:
        usage_reported_calls = calls if is_actual else 0
    normalized_cache = {"hit": None}
    if isinstance(cache, dict):
        normalized_cache = dict(cache)
    return {
        "op": str(op),
        "llm_calls": calls,
        "provider_attempts": attempts,
        "actual": is_actual,
        "input_tokens": inp if is_actual else None,
        "output_tokens": out if is_actual else None,
        "total_tokens": tot if is_actual else None,
        "char_proxy": dict(char_proxy) if isinstance(char_proxy, dict) else zero_char_proxy(),
        "tiktoken_proxy": (
            dict(tiktoken_proxy) if isinstance(tiktoken_proxy, dict) else zero_tiktoken_proxy()
        ),
        "cache": normalized_cache,
        "data_version": data_version,
        "spec_version": spec_version or SCHEMA_VERSION,
        "semantics_version": semantics_version or SEMANTICS_VERSION,
        "model": model,
        "recipient": str(recipient or "local:view"),
        "usage_version": USAGE_VERSION,
        "usage_complete": bool(usage_complete),
        "usage_reported_calls": max(0, int(usage_reported_calls or 0)),
        "provider_usage": provider_usage if is_actual else None,
        "estimated": not is_actual,
    }


def local_usage(op: str, **kwargs: Any) -> dict[str, Any]:
    """Zero-call usage for a local-only operation."""

    kwargs.setdefault("llm_calls", 0)
    kwargs.setdefault("provider_attempts", 0)
    kwargs.setdefault("actual", False)
    return make_usage(op, **kwargs)


def usage_fields(usage: dict[str, Any]) -> dict[str, Any]:
    """Collect the stable top-level accounting fields for API envelopes."""

    out: dict[str, Any] = {}
    for key in USAGE_TOP_KEYS:
        if key in usage:
            out[key] = usage[key]
    for key in (
        "total_tokens",
        "usage_version",
        "usage_complete",
        "usage_reported_calls",
        "estimated",
        "provider_usage",
    ):
        if key in usage:
            out[key] = usage[key]
    return out


def attach_usage(payload: dict[str, Any], usage: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with flattened usage fields and nested usage."""

    result = dict(payload)
    result.update(usage_fields(usage))
    result["usage"] = usage
    return result


def coerce_usage(value: Any, op: str = "unknown", **kwargs: Any) -> dict[str, Any]:
    """Best-effort usage for legacy/audit call-sites."""

    if isinstance(value, dict) and "llm_calls" in value and "char_proxy" in value:
        return dict(value)
    return local_usage(op, **kwargs)


__all__ = [
    "AUDIT_USAGE_KEYS",
    "ProviderResult",
    "SCHEMA_VERSION",
    "SEMANTICS_VERSION",
    "USAGE_TOP_KEYS",
    "USAGE_VERSION",
    "aggregate_reported",
    "attach_usage",
    "coerce_usage",
    "estimate_component_proxies",
    "estimate_proxies",
    "local_usage",
    "make_usage",
    "normalize_reported_usage",
    "usage_fields",
    "zero_char_proxy",
    "zero_tiktoken_proxy",
]

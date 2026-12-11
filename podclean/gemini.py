"""Gemini client wrapper: generation config, JSON schema, retries, fallback."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console

from podclean.runlog import RunLog

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - dependency declared in pyproject
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

console = Console()

# Google recommends Gemini 4 Hydrogen for new projects. Gemini 4 has no Flash
# model. Stable id, not a preview and not a *-latest alias.
# Source (3 Dec 2026): https://ai.google.dev/gemini-api/docs/models
# and https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen
DEFAULT_LLM_MODEL = "gemini-4-hydrogen"
# Newest stable Flash that is still served as itself (not auto-routed).
# https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash
DEFAULT_LLM_FALLBACK_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_LEVEL = "medium"

# Least to most thinking. Per-model sets are from
# https://ai.google.dev/gemini-api/docs/thinking (3 Dec 2026).
# gemini-3.8-flash rejects "minimal". gemini-4-hydrogen rejects "minimal"
# and accepts "xhigh". Unknown ids are passed through.
_THINKING_ORDER = ("minimal", "low", "medium", "high", "xhigh")
_SUPPORTED_THINKING: dict[str, frozenset[str]] = {
    "gemini-3.8-flash": frozenset({"low", "medium", "high"}),
    "gemini-3.6-flash": frozenset({"minimal", "low", "medium", "high"}),
    "gemini-4-hydrogen": frozenset({"low", "medium", "high", "xhigh"}),
}

RETRYABLE_CODES = {429, 503}

# Seconds to wait before each retry on one model (429 rate limit, 503,
# timeout, or a dropped connection). Three waits means up to four attempts
# on a model before falling back. Override with LLM_RETRY_WAITS="15,30,60".
DEFAULT_RETRY_WAITS: tuple[float, ...] = (15.0, 30.0, 60.0)

# Per-request HTTP timeout for google-genai. The SDK's HttpOptions.timeout
# is milliseconds; 0/None on Client means wait forever. A long detect call
# with high thinking on a ~hour episode can take a few minutes; 10 minutes
# is generous without hanging until the process is killed.
# Override with LLM_TIMEOUT_SECONDS. 0 disables the timeout.
DEFAULT_LLM_TIMEOUT_SECONDS = 600.0

# Transport / protocol failures that should retry like a 503. Matched by
# class name (and MRO) so we do not import httpx / httpx2 / httpcore2 —
# google-genai 3.7+ uses httpx2 by default.
_RETRYABLE_TRANSPORT_NAMES = frozenset(
    {
        "TimeoutException",
        "TimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "LocalProtocolError",
        "ProtocolError",
        "ConnectError",
        "ReadError",
        "WriteError",
        "NetworkError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "BrokenPipeError",
        "ServerDisconnectedError",
    }
)
_RETRYABLE_TRANSPORT_MESSAGE_RE = re.compile(
    r"server disconnected(?: without sending a response)?|"
    r"connection reset by peer|"
    r"connection aborted|"
    r"broken pipe|"
    r"read timeout|connect timeout|write timeout|"
    r"timed out",
    re.IGNORECASE,
)


def parse_retry_waits(value: str) -> tuple[float, ...]:
    """Parse ``"15,30,60"`` into seconds. Raises ValueError when invalid.

    An empty string is the default. ``"0"`` or ``"none"`` means no retries
    (one attempt per model).
    """
    text = (value or "").strip().lower()
    if text == "":
        return DEFAULT_RETRY_WAITS
    if text in {"0", "none", "off"}:
        return ()
    waits: list[float] = []
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        seconds = float(part)
        if seconds != seconds or seconds < 0 or seconds == float("inf"):
            raise ValueError(f"invalid wait {part!r}")
        waits.append(seconds)
    return tuple(waits)


def client_http_options(timeout_seconds: float) -> dict[str, int] | None:
    """Build google-genai ``http_options``. Timeout is milliseconds.

    ``timeout_seconds <= 0`` omits the timeout so the SDK waits forever
    (the previous default).
    """
    if timeout_seconds <= 0:
        return None
    return {"timeout": int(round(timeout_seconds * 1000))}


# Free-tier daily caps are per model. Retrying a 429 that is a daily quota
# error burns extra requests (and minutes) without recovering. Rate-limit
# 429s still retry; daily-quota 429s skip to the fallback or fail fast.
_DAILY_QUOTA_RE = re.compile(
    r"per[\s_-]*day|daily\s+quota|generaterequestsperday|requestsperday",
    re.IGNORECASE,
)
_MINUTE_QUOTA_RE = re.compile(
    r"per[\s_-]*minute|requestsperminute|generaterequestsperminute",
    re.IGNORECASE,
)
# Retry-After / retryDelay this long is a reset window, not a brief RPM pause.
_QUOTA_FAIL_FAST_DELAY_SECONDS = 300.0

DETECTION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ads": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first_id": {
                        "type": "integer",
                        "description": "Inclusive ID of the first ad transcript line",
                    },
                    "last_id": {
                        "type": "integer",
                        "description": "Inclusive ID of the last ad transcript line",
                    },
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                    "transcript_excerpt": {"type": "string"},
                },
                "required": ["first_id", "last_id", "confidence", "reason"],
            },
        }
    },
    "required": ["ads"],
}

VERIFY_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first_id": {"type": "integer"},
                    "last_id": {"type": "integer"},
                    "action": {
                        "type": "string",
                        "enum": ["accept", "reject", "adjust"],
                    },
                    "new_first_id": {"type": "integer"},
                    "new_last_id": {"type": "integer"},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["first_id", "last_id", "action"],
            },
        },
        "missed": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "first_id": {"type": "integer"},
                    "last_id": {"type": "integer"},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                    "transcript_excerpt": {"type": "string"},
                },
                "required": ["first_id", "last_id"],
            },
        },
    },
    "required": ["reviews"],
}

EDGE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "first_word_id": {
            "type": "integer",
            "description": "ID of the first word that is part of the ad",
        },
        "last_word_id": {
            "type": "integer",
            "description": "ID of the last word that is part of the ad",
        },
    },
    "required": ["first_word_id", "last_word_id"],
}

# One call that refines every ad region at once. Each item names the region
# it answers (the 1-based ``region`` label shown in the prompt) and picks word
# IDs from that region's own word list.
EDGE_BATCH_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "integer",
                        "description": "Region number from the prompt",
                    },
                    "first_word_id": {
                        "type": "integer",
                        "description": "ID of the first word that is part of the ad",
                    },
                    "last_word_id": {
                        "type": "integer",
                        "description": "ID of the last word that is part of the ad",
                    },
                },
                "required": ["region", "first_word_id", "last_word_id"],
            },
        }
    },
    "required": ["edges"],
}

_MODEL_VERSION_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?", re.IGNORECASE)


def gemini_major_version(model: str) -> int | None:
    """Return the leading Gemini generation number, or None if unknown."""
    match = _MODEL_VERSION_RE.search(model or "")
    if not match:
        return None
    return int(match.group(1))


def uses_thinking_level(model: str) -> bool:
    """Gemini 3+ uses thinking_level; 2.5 uses thinking_budget (we omit it)."""
    major = gemini_major_version(model)
    return major is not None and major >= 3


def sampling_params_supported(model: str) -> bool:
    """Gemini 3+ and 4 ignore temperature; we omit it unless the caller set one.

    The generateContent API documents temperature as ignored on Gemini 3.6
    Flash and newer, including ``gemini-4-hydrogen``. Sending it is not a
    400. The default path still omits it so an A/B on Hydrogen does not
    inherit a Gemini 2.5 temperature of 0.
    """
    major = gemini_major_version(model)
    return major is None or major < 3


def model_id(model: str) -> str:
    """Strip a ``models/`` prefix so lookups match the documented id."""
    text = (model or "").strip().lower()
    if text.startswith("models/"):
        return text[len("models/") :]
    return text


def supported_thinking_levels(model: str) -> frozenset[str] | None:
    """Return the documented thinking levels for *model*, or None if unknown."""
    return _SUPPORTED_THINKING.get(model_id(model))


def resolve_thinking_level(model: str, level: str | None) -> str | None:
    """Return a thinking level this model accepts.

    Unknown models keep the requested level. A known model that rejects the
    level gets the nearest supported neighbor (``minimal`` → ``low``,
    ``xhigh`` → ``high`` on Gemini 3.8 Flash).
    """
    if not level or not uses_thinking_level(model):
        return None
    supported = supported_thinking_levels(model)
    if supported is None or level in supported:
        return level
    index = _THINKING_ORDER.index(level)
    for distance in range(1, len(_THINKING_ORDER)):
        for candidate_index in (index - distance, index + distance):
            if 0 <= candidate_index < len(_THINKING_ORDER):
                candidate = _THINKING_ORDER[candidate_index]
                if candidate in supported:
                    console.print(
                        f"[yellow]thinking_level {level!r} is not supported on "
                        f"{model_id(model)}; using {candidate!r}.[/]"
                    )
                    return candidate
    return None


@dataclass(frozen=True)
class GenerationPlan:
    """Resolved generate_content settings for one model."""

    model: str
    temperature: float | None
    thinking_level: str | None
    response_mime_type: str | None
    response_schema: dict | None


def plan_generation(
    model: str,
    *,
    temperature: float | None = None,
    thinking_level: str | None = DEFAULT_THINKING_LEVEL,
    response_schema: dict | None = None,
    json_mode: bool = True,
) -> GenerationPlan:
    """Build a generation plan, varying fields by model family.

    * Gemini 3 and 4, including ``gemini-3.8-flash`` and
      ``gemini-4-hydrogen``: ``thinking_level`` (default medium, which both
      accept), JSON schema when requested, no temperature unless the caller
      set one. Unsupported levels are moved to the nearest accepted value.
    * Gemini 2.5 and earlier: temperature defaults to 0 when unset; no
      ``thinking_level`` (it 400s on those models).
    """
    level = normalize_thinking_level(thinking_level) if thinking_level else None
    level = resolve_thinking_level(model, level)

    temp = temperature
    if temp is None and sampling_params_supported(model):
        temp = 0.0
    if temp is not None and not sampling_params_supported(model) and temperature is None:
        # Unspecified: omit on Gemini 3+ rather than sending 0.
        temp = None

    mime = "application/json" if json_mode else None
    schema = response_schema if json_mode else None
    return GenerationPlan(
        model=model,
        temperature=temp,
        thinking_level=level,
        response_mime_type=mime,
        response_schema=schema,
    )


def normalize_thinking_level(value: str) -> str | None:
    text = value.strip().lower()
    if text in {"", "auto", "default", "none", "off"}:
        return None
    aliases = {
        "min": "minimal",
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "med": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "x-high": "xhigh",
    }
    if text not in aliases:
        raise ValueError(
            f"Invalid thinking level {value!r}. "
            "Use minimal, low, medium, high, or xhigh."
        )
    return aliases[text]


@dataclass
class GeminiResult:
    """One generate_content outcome, including observability fields."""

    text: str
    model: str
    model_version: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    used_fallback: bool = False
    plan: GenerationPlan | None = None


def usage_from_response(response: Any) -> dict[str, Any]:
    """Pull token counts off a google-genai response, if present."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {}
    fields = (
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "thoughts_token_count",
        "cached_content_token_count",
    )
    usage: dict[str, Any] = {}
    for name in fields:
        value = getattr(meta, name, None)
        if value is not None:
            usage[name] = value
    return usage


class GeminiQuotaExceeded(RuntimeError):
    """Daily Gemini request quota is exhausted on the configured models."""


_STATUS_CODES = {"RESOURCE_EXHAUSTED": 429, "UNAVAILABLE": 503}


def _error_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            if value.isdigit():
                return int(value)
            mapped = _STATUS_CODES.get(value.upper())
            if mapped is not None:
                return mapped
    return None


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield *exc* and its ``__cause__`` / ``__context__`` chain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def is_retryable_transport_error(exc: BaseException) -> bool:
    """True for timeouts, disconnects, and similar HTTP transport failures."""
    for item in _exception_chain(exc):
        for cls in type(item).__mro__:
            if cls.__name__ in _RETRYABLE_TRANSPORT_NAMES:
                return True
        if _RETRYABLE_TRANSPORT_MESSAGE_RE.search(str(item)):
            return True
    return False


def is_retryable_error(exc: BaseException) -> bool:
    """True when the error should retry then fall back (like 429/503)."""
    code = _error_code(exc)
    if code in RETRYABLE_CODES:
        return True
    return is_retryable_transport_error(exc)


def _error_label(exc: BaseException, code: int | None) -> str:
    """Short label for retry / fallback log lines."""
    if code is not None:
        return str(code)
    for item in _exception_chain(exc):
        name = type(item).__name__
        lowered = name.lower()
        if "timeout" in lowered:
            return "timeout"
        if name in {"RemoteProtocolError", "ServerDisconnectedError"}:
            return "disconnect"
        if name in _RETRYABLE_TRANSPORT_NAMES:
            return name
    if is_retryable_transport_error(exc):
        return "transport error"
    return type(exc).__name__


def _flatten_error(exc: BaseException) -> str:
    """Concatenate message, status, and nested details for quota matching."""
    parts: list[str] = [str(exc)]
    for attr in ("message", "status", "reason", "details", "error"):
        value = getattr(exc, attr, None)
        if value is None or value is exc:
            continue
        if isinstance(value, (dict, list)):
            try:
                parts.append(json.dumps(value, default=str))
            except TypeError:
                parts.append(str(value))
        else:
            parts.append(str(value))
    return " ".join(parts)


def _retry_delay_seconds(exc: BaseException) -> float | None:
    """Best-effort Retry-After / retryDelay from a Gemini error."""
    for attr in ("retry_delay", "retryDelay", "retry_after"):
        value = getattr(exc, attr, None)
        parsed = _parse_delay(value)
        if parsed is not None:
            return parsed
    details = getattr(exc, "details", None)
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            for key in ("retryDelay", "retry_delay"):
                parsed = _parse_delay(item.get(key))
                if parsed is not None:
                    return parsed
            metadata = item.get("metadata")
            if isinstance(metadata, dict):
                for key in ("retryDelay", "retry_delay", "retry_after"):
                    parsed = _parse_delay(metadata.get(key))
                    if parsed is not None:
                        return parsed
    match = re.search(
        r"retry[\s_-]*(?:after|delay)\D+(\d+(?:\.\d+)?)\s*(s|sec|seconds|m|min|minutes)?",
        _flatten_error(exc),
        re.IGNORECASE,
    )
    if match:
        amount = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit.startswith("m"):
            amount *= 60
        return amount
    return None


def _parse_delay(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    seconds = getattr(value, "total_seconds", None)
    if callable(seconds):
        try:
            return float(seconds())
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict):
        if "seconds" in value:
            try:
                extra = float(value.get("nanos", 0) or 0) / 1_000_000_000
                return float(value["seconds"]) + extra
            except (TypeError, ValueError):
                return None
        for key in ("retryDelay", "retry_delay"):
            parsed = _parse_delay(value.get(key))
            if parsed is not None:
                return parsed
    if isinstance(value, str):
        text = value.strip().lower()
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(s|sec|seconds|m|min|minutes)?", text)
        if match:
            amount = float(match.group(1))
            unit = (match.group(2) or "s")
            if unit.startswith("m"):
                amount *= 60
            return amount
    return None


def is_daily_quota_error(exc: BaseException) -> bool:
    """True when a 429 looks like a daily quota, not a brief rate limit."""
    blob = _flatten_error(exc)
    daily = bool(_DAILY_QUOTA_RE.search(blob))
    per_minute = bool(_MINUTE_QUOTA_RE.search(blob))
    if daily:
        return True
    if per_minute:
        return False
    delay = _retry_delay_seconds(exc)
    if delay is not None and delay >= _QUOTA_FAIL_FAST_DELAY_SECONDS:
        return True
    return False


def _quota_message(models: list[str]) -> str:
    tried = " and ".join(models)
    return (
        f"Gemini daily quota exceeded on {tried}. "
        "The free tier allows 20 requests per day per model. "
        "Wait until the quota resets (typically midnight Pacific) "
        "or use a paid plan / a model that still has quota "
        "(LLM_MODEL / LLM_FALLBACK_MODEL)."
    )


class GeminiClient:
    """Thin wrapper around ``google.genai.Client`` with retries and fallback."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_LLM_MODEL,
        fallback_model: str | None = DEFAULT_LLM_FALLBACK_MODEL,
        temperature: float | None = None,
        thinking_level: str | None = DEFAULT_THINKING_LEVEL,
        max_retries: int | None = None,
        retry_base_seconds: float | None = None,
        retry_waits: tuple[float, ...] | list[float] | None = None,
        timeout_seconds: float | None = None,
        run_log: RunLog | None = None,
        inner: Any | None = None,
    ) -> None:
        self.model = model
        self.fallback_model = fallback_model or None
        if self.fallback_model == self.model:
            self.fallback_model = None
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.timeout_seconds = (
            DEFAULT_LLM_TIMEOUT_SECONDS
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        # ``retry_waits`` wins. The older linear form (``max_retries`` attempts,
        # ``retry_base_seconds`` * n) is kept for callers that still pass it.
        if retry_waits is not None:
            self.retry_waits = tuple(float(w) for w in retry_waits)
        elif max_retries is not None or retry_base_seconds is not None:
            attempts = max(1, 3 if max_retries is None else max_retries)
            base = 15.0 if retry_base_seconds is None else retry_base_seconds
            self.retry_waits = tuple(base * (n + 1) for n in range(attempts - 1))
        else:
            self.retry_waits = DEFAULT_RETRY_WAITS
        self.max_retries = len(self.retry_waits) + 1
        self.retry_base_seconds = self.retry_waits[0] if self.retry_waits else 0.0
        # Request accounting for this client (one client per episode).
        self.request_count = 0
        self.failed_request_count = 0
        self.requests_by_call: dict[str, int] = {}
        self.fallback_request_count = 0
        self.run_log = run_log
        if inner is not None:
            self._inner = inner
        else:
            if genai is None:
                raise ImportError(
                    "google-genai is not installed. "
                    "Reinstall PodClean with: uv tool install ."
                )
            http_options = client_http_options(self.timeout_seconds)
            if http_options is None:
                self._inner = genai.Client(api_key=api_key)
            else:
                self._inner = genai.Client(
                    api_key=api_key, http_options=http_options
                )

    def generate(
        self,
        prompt: str,
        *,
        schema: dict | None = None,
        call_name: str = "call",
        json_mode: bool = True,
    ) -> GeminiResult:
        """Call Gemini, retrying 429/503 and transport failures, then falling back.

        Timeouts, dropped connections, and similar transport errors use the
        same wait sequence as a 503. Daily-quota 429s skip remaining retries
        on that model (they cannot recover until the cap resets) and move to
        the fallback, or fail with :class:`GeminiQuotaExceeded`.
        """
        models = [self.model]
        if self.fallback_model:
            models.append(self.fallback_model)

        last_error: BaseException | None = None
        quota_exhausted: list[str] = []
        for model_index, model in enumerate(models):
            used_fallback = model_index > 0
            if used_fallback:
                reason = (
                    "daily quota"
                    if quota_exhausted
                    else "retries"
                )
                console.print(
                    f"[yellow]Falling back to model[/] [cyan]{model}[/] "
                    f"after {reason} on {self.model}"
                )
            plan = plan_generation(
                model,
                temperature=self.temperature,
                thinking_level=self.thinking_level,
                response_schema=schema,
                json_mode=json_mode,
            )
            attempts = len(self.retry_waits) + 1
            daily_quota = False
            for attempt in range(attempts):
                self._count_request(call_name, used_fallback)
                try:
                    result = self._once(prompt, plan)
                    result.used_fallback = used_fallback
                    self._record(call_name, prompt, result, schema)
                    return result
                except Exception as exc:
                    self.failed_request_count += 1
                    last_error = exc
                    code = _error_code(exc)
                    retryable = is_retryable_error(exc)
                    # Daily quota is an HTTP 429/503 signature, not a
                    # disconnect whose message happens to mention quota.
                    daily_quota = (
                        code in RETRYABLE_CODES and is_daily_quota_error(exc)
                    )
                    label = _error_label(exc, code)
                    if daily_quota:
                        quota_exhausted.append(model)
                        console.print(
                            f"[yellow]Gemini daily quota exceeded on[/] "
                            f"[cyan]{model}[/] "
                            f"(free tier is 20 requests/day per model)."
                        )
                        break
                    if retryable and attempt < attempts - 1:
                        wait = self.retry_waits[attempt]
                        console.print(
                            f"[yellow]Gemini {label} on {model}. "
                            f"Waiting {wait:.0f}s before retry "
                            f"{attempt + 1}/{attempts}…[/]"
                        )
                        time.sleep(wait)
                        continue
                    if retryable and model_index < len(models) - 1:
                        console.print(
                            f"[yellow]Gemini {label} on {model} after retries.[/]"
                        )
                        break
                    if retryable:
                        tried = " then ".join(models[: model_index + 1])
                        console.print(
                            f"[bold red]Gemini {label} after retries on "
                            f"{tried}:[/] {exc}"
                        )
                    else:
                        console.print(f"[bold red]Gemini API error:[/] {exc}")
                    raise
            if daily_quota and model_index < len(models) - 1:
                continue
            if daily_quota:
                message = _quota_message(quota_exhausted or [model])
                console.print(f"[bold red]{message}[/]")
                raise GeminiQuotaExceeded(message) from last_error
        assert last_error is not None
        raise last_error

    def _count_request(self, call_name: str, used_fallback: bool) -> None:
        self.request_count += 1
        self.requests_by_call[call_name] = (
            self.requests_by_call.get(call_name, 0) + 1
        )
        if used_fallback:
            self.fallback_request_count += 1

    def usage_stats(self) -> dict[str, Any]:
        """Requests sent to the API so far (retries and fallback included)."""
        return {
            "requests": self.request_count,
            "failed_requests": self.failed_request_count,
            "fallback_requests": self.fallback_request_count,
            "by_call": dict(self.requests_by_call),
        }

    def _once(self, prompt: str, plan: GenerationPlan) -> GeminiResult:
        if types is None:
            raise ImportError("google-genai is not installed")

        config_kwargs: dict[str, Any] = {}
        if plan.response_mime_type:
            config_kwargs["response_mime_type"] = plan.response_mime_type
        if plan.response_schema is not None:
            config_kwargs["response_schema"] = plan.response_schema
        if plan.temperature is not None:
            config_kwargs["temperature"] = plan.temperature
        if plan.thinking_level:
            thinking_kwargs: dict[str, Any] = {
                "thinking_level": _thinking_level_for_sdk(plan.thinking_level)
            }
            config_kwargs["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        response = self._inner.models.generate_content(
            model=plan.model,
            contents=prompt,
            config=config,
        )
        text = getattr(response, "text", None) or ""
        version = getattr(response, "model_version", None) or getattr(
            response, "model", None
        )
        return GeminiResult(
            text=text,
            model=plan.model,
            model_version=str(version) if version else None,
            usage=usage_from_response(response),
            plan=plan,
        )

    def _record(
        self,
        call_name: str,
        prompt: str,
        result: GeminiResult,
        schema: dict | None,
    ) -> None:
        if self.run_log is None:
            return
        extra = {
            "temperature": result.plan.temperature if result.plan else None,
            "thinking_level": result.plan.thinking_level if result.plan else None,
        }
        self.run_log.log_llm_call(
            call_name,
            model=result.model,
            prompt=prompt,
            response_text=result.text,
            response_schema=schema,
            model_version=result.model_version,
            usage=result.usage,
            used_fallback=result.used_fallback,
            extra=extra,
        )
        console.print(
            f"  LLM [cyan]{result.model}[/]"
            + (
                f" (answered as [cyan]{result.model_version}[/])"
                if result.model_version and result.model_version != result.model
                else ""
            )
            + (
                f"  tokens in={result.usage.get('prompt_token_count', '?')} "
                f"out={result.usage.get('candidates_token_count', '?')}"
                if result.usage
                else ""
            )
        )


def _thinking_level_for_sdk(level: str) -> Any:
    """Pass an enum if this SDK version has ThinkingLevel, else the string."""
    if types is None:
        return level
    enum = getattr(types, "ThinkingLevel", None)
    if enum is not None:
        for name in (level.upper(), level):
            value = getattr(enum, name, None)
            if value is not None:
                return value
    return level

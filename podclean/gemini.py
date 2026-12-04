"""Gemini client wrapper: generation config, JSON schema, retries, fallback."""

from __future__ import annotations

import re
import time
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


def _error_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    status = getattr(exc, "status", None)
    if isinstance(status, str) and status.isdigit():
        return int(status)
    return None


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
        max_retries: int = 3,
        retry_base_seconds: float = 15.0,
        run_log: RunLog | None = None,
        inner: Any | None = None,
    ) -> None:
        self.model = model
        self.fallback_model = fallback_model or None
        if self.fallback_model == self.model:
            self.fallback_model = None
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.run_log = run_log
        if inner is not None:
            self._inner = inner
        else:
            if genai is None:
                raise ImportError(
                    "google-genai is not installed. "
                    "Reinstall PodClean with: uv tool install ."
                )
            self._inner = genai.Client(api_key=api_key)

    def generate(
        self,
        prompt: str,
        *,
        schema: dict | None = None,
        call_name: str = "call",
        json_mode: bool = True,
    ) -> GeminiResult:
        """Call Gemini, retrying 429/503, then falling back to a second model."""
        models = [self.model]
        if self.fallback_model:
            models.append(self.fallback_model)

        last_error: BaseException | None = None
        for model_index, model in enumerate(models):
            used_fallback = model_index > 0
            if used_fallback:
                console.print(
                    f"[yellow]Falling back to model[/] [cyan]{model}[/] "
                    f"after retries on {self.model}"
                )
            plan = plan_generation(
                model,
                temperature=self.temperature,
                thinking_level=self.thinking_level,
                response_schema=schema,
                json_mode=json_mode,
            )
            attempts = max(1, self.max_retries)
            for attempt in range(attempts):
                try:
                    result = self._once(prompt, plan)
                    result.used_fallback = used_fallback
                    self._record(call_name, prompt, result, schema)
                    return result
                except Exception as exc:
                    last_error = exc
                    code = _error_code(exc)
                    retryable = code in RETRYABLE_CODES
                    if retryable and attempt < attempts - 1:
                        wait = self.retry_base_seconds * (attempt + 1)
                        console.print(
                            f"[yellow]Gemini {code} on {model}. "
                            f"Waiting {wait:.0f}s before retry "
                            f"{attempt + 1}/{attempts}…[/]"
                        )
                        time.sleep(wait)
                        continue
                    if retryable and model_index < len(models) - 1:
                        console.print(
                            f"[yellow]Gemini {code} on {model} after retries.[/]"
                        )
                        break
                    console.print(f"[bold red]Gemini API error:[/] {exc}")
                    raise
        assert last_error is not None
        raise last_error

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

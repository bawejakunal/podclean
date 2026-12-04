"""Tests for Gemini generation planning, JSON schema, and fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase

from podclean.gemini import (
    DEFAULT_LLM_FALLBACK_MODEL,
    DEFAULT_LLM_MODEL,
    DETECTION_RESPONSE_SCHEMA,
    RETRYABLE_CODES,
    GeminiClient,
    GeminiQuotaExceeded,
    GeminiResult,
    _error_code,
    is_daily_quota_error,
    plan_generation,
    sampling_params_supported,
    uses_thinking_level,
)


class ModelFamilyTest(TestCase):
    def test_default_model_is_gemini_4_hydrogen(self) -> None:
        self.assertEqual(DEFAULT_LLM_MODEL, "gemini-4-hydrogen")
        self.assertEqual(DEFAULT_LLM_FALLBACK_MODEL, "gemini-3.8-flash")
        self.assertNotIn("lite", DEFAULT_LLM_MODEL)
        self.assertNotIn("preview", DEFAULT_LLM_MODEL)
        self.assertNotIn("latest", DEFAULT_LLM_MODEL)

    def test_gemini3_and_4_use_thinking_level_not_default_sampling(self) -> None:
        self.assertTrue(uses_thinking_level("gemini-3.8-flash"))
        self.assertTrue(uses_thinking_level("gemini-3.6-flash"))
        self.assertTrue(uses_thinking_level("gemini-4-hydrogen"))
        self.assertFalse(uses_thinking_level("gemini-2.5-flash"))
        self.assertFalse(sampling_params_supported("gemini-3.8-flash"))
        self.assertFalse(sampling_params_supported("gemini-4-hydrogen"))
        self.assertTrue(sampling_params_supported("gemini-2.5-flash"))


class PlanGenerationTest(TestCase):
    def test_gemini38_omits_temperature_and_sets_medium(self) -> None:
        plan = plan_generation(
            "gemini-3.8-flash",
            response_schema=DETECTION_RESPONSE_SCHEMA,
        )
        self.assertIsNone(plan.temperature)
        self.assertEqual(plan.thinking_level, "medium")
        self.assertEqual(plan.response_mime_type, "application/json")
        self.assertEqual(plan.response_schema, DETECTION_RESPONSE_SCHEMA)

    def test_explicit_temperature_is_kept_when_set(self) -> None:
        plan = plan_generation("gemini-3.8-flash", temperature=0.0)
        self.assertEqual(plan.temperature, 0.0)

    def test_unsupported_thinking_levels_move_to_a_neighbor(self) -> None:
        self.assertEqual(
            plan_generation("gemini-3.8-flash", thinking_level="minimal").thinking_level,
            "low",
        )
        self.assertEqual(
            plan_generation("gemini-3.8-flash", thinking_level="xhigh").thinking_level,
            "high",
        )
        self.assertEqual(
            plan_generation("gemini-3.6-flash", thinking_level="xhigh").thinking_level,
            "high",
        )
        self.assertEqual(
            plan_generation("gemini-3.6-flash", thinking_level="minimal").thinking_level,
            "minimal",
        )

    def test_hydrogen_keeps_json_schema_medium_and_xhigh(self) -> None:
        plan = plan_generation(
            "gemini-4-hydrogen",
            response_schema=DETECTION_RESPONSE_SCHEMA,
        )
        self.assertIsNone(plan.temperature)
        self.assertEqual(plan.thinking_level, "medium")
        self.assertEqual(plan.response_mime_type, "application/json")
        self.assertEqual(plan.response_schema, DETECTION_RESPONSE_SCHEMA)
        high = plan_generation("gemini-4-hydrogen", thinking_level="xhigh")
        self.assertEqual(high.thinking_level, "xhigh")
        self.assertIsNone(high.temperature)
        minimal = plan_generation("gemini-4-hydrogen", thinking_level="minimal")
        self.assertEqual(minimal.thinking_level, "low")

    def test_gemini25_defaults_temperature_zero_and_no_thinking_level(self) -> None:
        plan = plan_generation("gemini-2.5-flash")
        self.assertEqual(plan.temperature, 0.0)
        self.assertIsNone(plan.thinking_level)

    def test_schema_includes_first_and_last_id(self) -> None:
        props = DETECTION_RESPONSE_SCHEMA["properties"]["ads"]["items"]["properties"]
        self.assertIn("first_id", props)
        self.assertIn("last_id", props)
        self.assertNotIn("start", props)
        self.assertNotIn("end", props)


class _FakeAPIError(Exception):
    def __init__(
        self,
        code: int | str = 429,
        message: str = "busy",
        *,
        status: str | None = None,
        details: object = None,
        retry_delay: object = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        if status is not None:
            self.status = status
        if details is not None:
            self.details = details
        if retry_delay is not None:
            self.retry_delay = retry_delay


class _FakeModels:
    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FallbackClientTest(TestCase):
    def test_falls_back_after_retryable_errors(self) -> None:
        ok = SimpleNamespace(
            text='{"ads": []}',
            model_version="gemini-3.8-flash-actual",
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=4,
                total_token_count=14,
            ),
        )
        inner = SimpleNamespace(
            models=_FakeModels(
                [
                    _FakeAPIError(429),
                    _FakeAPIError(503),
                    _FakeAPIError(503),
                    ok,
                ]
            )
        )
        client = GeminiClient(
            "key",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            max_retries=3,
            retry_base_seconds=0,
            inner=inner,
        )
        result = client.generate("prompt", schema=DETECTION_RESPONSE_SCHEMA, call_name="t")
        self.assertIsInstance(result, GeminiResult)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.model, "gemini-3.8-flash")
        self.assertEqual(result.model_version, "gemini-3.8-flash-actual")
        self.assertEqual(result.usage["prompt_token_count"], 10)
        self.assertEqual(len(inner.models.calls), 4)
        self.assertEqual(inner.models.calls[-1]["model"], "gemini-3.8-flash")

    def test_retryable_codes_are_429_and_503(self) -> None:
        self.assertEqual(RETRYABLE_CODES, {429, 503})

    def test_max_retries_zero_still_makes_one_request(self) -> None:
        ok = SimpleNamespace(
            text='{"ads": []}',
            model_version="gemini-3.8-flash",
            usage_metadata=None,
        )
        inner = SimpleNamespace(models=_FakeModels([ok]))
        client = GeminiClient(
            "key",
            model="gemini-3.8-flash",
            fallback_model="",
            max_retries=0,
            retry_base_seconds=0,
            inner=inner,
        )
        result = client.generate("prompt", call_name="t")
        self.assertEqual(result.text, '{"ads": []}')
        self.assertEqual(len(inner.models.calls), 1)

    def test_daily_quota_skips_retries_and_uses_fallback(self) -> None:
        ok = SimpleNamespace(
            text='{"ads": []}',
            model_version="gemini-3.8-flash-actual",
            usage_metadata=None,
        )
        inner = SimpleNamespace(
            models=_FakeModels(
                [
                    _FakeAPIError(
                        429,
                        "You exceeded your current quota",
                        details=[
                            {
                                "reason": "RATE_LIMIT_EXCEEDED",
                                "metadata": {
                                    "quota_limit": (
                                        "GenerateRequestsPerDayPerProjectPerModel"
                                    )
                                },
                            }
                        ],
                    ),
                    ok,
                ]
            )
        )
        client = GeminiClient(
            "key",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            max_retries=3,
            retry_base_seconds=0,
            inner=inner,
        )
        result = client.generate("prompt", schema=DETECTION_RESPONSE_SCHEMA, call_name="t")
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.model, "gemini-3.8-flash")
        self.assertEqual(len(inner.models.calls), 2)
        self.assertEqual(inner.models.calls[0]["model"], "gemini-4-hydrogen")
        self.assertEqual(inner.models.calls[1]["model"], "gemini-3.8-flash")

    def test_daily_quota_on_both_models_fails_fast(self) -> None:
        daily = _FakeAPIError(
            429,
            "RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel",
        )
        inner = SimpleNamespace(models=_FakeModels([daily, daily]))
        client = GeminiClient(
            "key",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            max_retries=3,
            retry_base_seconds=0,
            inner=inner,
        )
        with self.assertRaises(GeminiQuotaExceeded) as raised:
            client.generate("prompt", call_name="t")
        self.assertIn("20 requests per day", str(raised.exception))
        self.assertIn("gemini-4-hydrogen", str(raised.exception))
        self.assertIn("gemini-3.8-flash", str(raised.exception))
        self.assertEqual(len(inner.models.calls), 2)


class DailyQuotaDetectionTest(TestCase):
    def test_per_day_limit_is_daily_quota(self) -> None:
        exc = _FakeAPIError(
            429,
            "quota exceeded",
            details=[{"metadata": {"quota_limit": "GenerateRequestsPerDay"}}],
        )
        self.assertTrue(is_daily_quota_error(exc))

    def test_per_minute_limit_is_not_daily_quota(self) -> None:
        exc = _FakeAPIError(
            429,
            "quota exceeded",
            details=[{"metadata": {"quota_limit": "GenerateRequestsPerMinute"}}],
        )
        self.assertFalse(is_daily_quota_error(exc))

    def test_long_retry_delay_is_treated_as_daily_quota(self) -> None:
        exc = _FakeAPIError(429, "RESOURCE_EXHAUSTED", retry_delay="3600s")
        self.assertTrue(is_daily_quota_error(exc))

    def test_short_retry_delay_is_not_daily_quota(self) -> None:
        exc = _FakeAPIError(429, "RESOURCE_EXHAUSTED", retry_delay="15s")
        self.assertFalse(is_daily_quota_error(exc))

    def test_string_status_resource_exhausted_maps_to_429(self) -> None:
        exc = _FakeAPIError("RESOURCE_EXHAUSTED", "busy", status="RESOURCE_EXHAUSTED")
        self.assertEqual(_error_code(exc), 429)

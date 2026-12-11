"""Tests for Gemini generation planning, JSON schema, and fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock
from unittest import TestCase

from podclean.gemini import (
    DEFAULT_LLM_FALLBACK_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_RETRY_WAITS,
    DETECTION_RESPONSE_SCHEMA,
    EDGE_BATCH_RESPONSE_SCHEMA,
    RETRYABLE_CODES,
    GeminiClient,
    GeminiQuotaExceeded,
    GeminiResult,
    _error_code,
    client_http_options,
    is_daily_quota_error,
    is_retryable_error,
    is_retryable_transport_error,
    parse_retry_waits,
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


class RemoteProtocolError(Exception):
    """Stand-in for httpx2 / httpcore2 RemoteProtocolError."""


class ReadTimeout(Exception):
    """Stand-in for httpx ReadTimeout / TimeoutException subclasses."""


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


def _ok(text: str = '{"ads": []}') -> SimpleNamespace:
    return SimpleNamespace(text=text, model_version="m", usage_metadata=None)


class RetryWaitsTest(TestCase):
    def _client(self, script, **kwargs) -> tuple[GeminiClient, SimpleNamespace]:
        inner = SimpleNamespace(models=_FakeModels(script))
        client = GeminiClient(
            "key",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            inner=inner,
            **kwargs,
        )
        return client, inner

    def test_default_waits_are_15_30_60(self) -> None:
        self.assertEqual(DEFAULT_RETRY_WAITS, (15.0, 30.0, 60.0))
        client, _ = self._client([])
        self.assertEqual(client.retry_waits, (15.0, 30.0, 60.0))

    def test_503s_wait_15_30_60_before_falling_back(self) -> None:
        script = [_FakeAPIError(503)] * 4 + [_ok()]
        client, inner = self._client(script)
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="detect")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [15.0, 30.0, 60.0])
        self.assertTrue(result.used_fallback)
        models = [c["model"] for c in inner.models.calls]
        self.assertEqual(models, ["gemini-4-hydrogen"] * 4 + ["gemini-3.8-flash"])

    def test_a_503_that_clears_on_the_longer_wait_stays_on_the_main_model(self) -> None:
        script = [_FakeAPIError(503)] * 3 + [_ok()]
        client, inner = self._client(script)
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="detect")
        self.assertFalse(result.used_fallback)
        self.assertEqual(len(sleep.call_args_list), 3)
        self.assertEqual(client.request_count, 4)

    def test_waits_are_configurable(self) -> None:
        client, inner = self._client(
            [_FakeAPIError(503), _FakeAPIError(503), _ok()], retry_waits=(1.0, 2.0)
        )
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            client.generate("p", call_name="x")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1.0, 2.0])
        self.assertEqual(len(inner.models.calls), 3)

    def test_empty_waits_means_one_attempt_per_model(self) -> None:
        client, inner = self._client([_FakeAPIError(503), _ok()], retry_waits=())
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="x")
        sleep.assert_not_called()
        self.assertTrue(result.used_fallback)

    def test_legacy_linear_arguments_still_work(self) -> None:
        client, _ = self._client([], max_retries=3, retry_base_seconds=10)
        self.assertEqual(client.retry_waits, (10.0, 20.0))

    def test_parse_retry_waits(self) -> None:
        self.assertEqual(parse_retry_waits("15,30,60"), (15.0, 30.0, 60.0))
        self.assertEqual(parse_retry_waits(" 5  10 "), (5.0, 10.0))
        self.assertEqual(parse_retry_waits(""), DEFAULT_RETRY_WAITS)
        self.assertEqual(parse_retry_waits("0"), ())
        for bad in ("abc", "-5", "10,x"):
            with self.assertRaises(ValueError):
                parse_retry_waits(bad)


class RequestCountingTest(TestCase):
    def test_counts_every_request_including_retries_and_fallback(self) -> None:
        inner = SimpleNamespace(
            models=_FakeModels([_FakeAPIError(503), _ok(), _ok()])
        )
        client = GeminiClient(
            "key", model="a", fallback_model="b", retry_waits=(0,), inner=inner
        )
        client.generate("p", call_name="detect")
        client.generate("p", call_name="verify")
        stats = client.usage_stats()
        self.assertEqual(stats["requests"], 3)
        self.assertEqual(stats["failed_requests"], 1)
        self.assertEqual(stats["fallback_requests"], 0)
        self.assertEqual(stats["by_call"], {"detect": 2, "verify": 1})

    def test_fallback_requests_are_counted(self) -> None:
        inner = SimpleNamespace(models=_FakeModels([_FakeAPIError(503), _ok()]))
        client = GeminiClient(
            "key", model="a", fallback_model="b", retry_waits=(), inner=inner
        )
        client.generate("p", call_name="detect")
        self.assertEqual(client.usage_stats()["fallback_requests"], 1)


class EdgeBatchSchemaTest(TestCase):
    def test_schema_requires_region_and_word_ids(self) -> None:
        item = EDGE_BATCH_RESPONSE_SCHEMA["properties"]["edges"]["items"]
        self.assertEqual(
            set(item["required"]), {"region", "first_word_id", "last_word_id"}
        )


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


class TimeoutClientTest(TestCase):
    def test_default_timeout_is_ten_minutes(self) -> None:
        self.assertEqual(DEFAULT_LLM_TIMEOUT_SECONDS, 600.0)
        self.assertEqual(client_http_options(600.0), {"timeout": 600_000})
        self.assertIsNone(client_http_options(0))

    def test_timeout_is_passed_to_the_sdk_client(self) -> None:
        with mock.patch("podclean.gemini.genai") as genai_mod:
            genai_mod.Client.return_value = SimpleNamespace(
                models=_FakeModels([])
            )
            client = GeminiClient("secret-key", timeout_seconds=90)
        genai_mod.Client.assert_called_once_with(
            api_key="secret-key",
            http_options={"timeout": 90_000},
        )
        self.assertEqual(client.timeout_seconds, 90)

    def test_zero_timeout_omits_http_options(self) -> None:
        with mock.patch("podclean.gemini.genai") as genai_mod:
            genai_mod.Client.return_value = SimpleNamespace(
                models=_FakeModels([])
            )
            GeminiClient("secret-key", timeout_seconds=0)
        genai_mod.Client.assert_called_once_with(api_key="secret-key")


class TransportRetryTest(TestCase):
    def _client(self, script, **kwargs) -> tuple[GeminiClient, SimpleNamespace]:
        inner = SimpleNamespace(models=_FakeModels(script))
        client = GeminiClient(
            "key",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            inner=inner,
            **kwargs,
        )
        return client, inner

    def test_disconnect_is_retryable(self) -> None:
        exc = RemoteProtocolError("Server disconnected without sending a response")
        self.assertTrue(is_retryable_transport_error(exc))
        self.assertTrue(is_retryable_error(exc))
        wrapped = RuntimeError("request failed")
        wrapped.__cause__ = exc
        self.assertTrue(is_retryable_transport_error(wrapped))
        self.assertTrue(is_retryable_error(ReadTimeout("The read operation timed out")))
        self.assertFalse(is_retryable_error(_FakeAPIError(400, "bad request")))

    def test_disconnect_retries_then_succeeds(self) -> None:
        script = [
            RemoteProtocolError("Server disconnected without sending a response"),
            _ok(),
        ]
        client, inner = self._client(script, retry_waits=(0,))
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="detect")
        sleep.assert_called_once_with(0.0)
        self.assertFalse(result.used_fallback)
        self.assertEqual(len(inner.models.calls), 2)
        self.assertEqual(inner.models.calls[-1]["model"], "gemini-4-hydrogen")
        stats = client.usage_stats()
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(stats["failed_requests"], 1)
        self.assertEqual(stats["fallback_requests"], 0)
        self.assertEqual(stats["by_call"], {"detect": 2})

    def test_repeated_disconnects_fall_back(self) -> None:
        disconnect = RemoteProtocolError(
            "Server disconnected without sending a response"
        )
        script = [disconnect] * 4 + [_ok()]
        client, inner = self._client(script)
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="detect")
        self.assertEqual(
            [c.args[0] for c in sleep.call_args_list], [15.0, 30.0, 60.0]
        )
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.model, "gemini-3.8-flash")
        models = [c["model"] for c in inner.models.calls]
        self.assertEqual(models, ["gemini-4-hydrogen"] * 4 + ["gemini-3.8-flash"])
        stats = client.usage_stats()
        self.assertEqual(stats["requests"], 5)
        self.assertEqual(stats["failed_requests"], 4)
        self.assertEqual(stats["fallback_requests"], 1)

    def test_read_timeout_retries_like_503(self) -> None:
        script = [ReadTimeout("The read operation timed out")] * 4 + [_ok()]
        client, inner = self._client(script)
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="detect")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [15.0, 30.0, 60.0])
        self.assertTrue(result.used_fallback)
        models = [c["model"] for c in inner.models.calls]
        self.assertEqual(models, ["gemini-4-hydrogen"] * 4 + ["gemini-3.8-flash"])

    def test_daily_quota_still_skips_retries(self) -> None:
        daily = _FakeAPIError(
            429,
            "RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel",
        )
        client, inner = self._client([daily, _ok()], retry_waits=(15.0, 30.0))
        with mock.patch("podclean.gemini.time.sleep") as sleep:
            result = client.generate("p", call_name="detect")
        sleep.assert_not_called()
        self.assertTrue(result.used_fallback)
        self.assertEqual(len(inner.models.calls), 2)

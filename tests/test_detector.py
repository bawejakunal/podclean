"""Tests for Gemini ad-detection prompts, ID mapping, and pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from podclean import config as config_mod
from podclean.config import Config
from podclean.detector import (
    _DETECTION_SYSTEM_PROMPT,
    _VERIFICATION_SYSTEM_PROMPT,
    AdDetector,
    apply_verification,
    estimate_prompt_tokens,
    parse_detection_payload,
    timestamp_label_to_seconds,
)
from podclean.gemini import GeminiResult
from podclean.models import TranscriptSegment, Word
from podclean.transcript import TranscriptIndex


class TimestampLabelToSecondsTest(TestCase):
    def test_numeric_seconds_pass_through(self) -> None:
        self.assertEqual(timestamp_label_to_seconds(724), 724.0)
        self.assertEqual(timestamp_label_to_seconds(724.5), 724.5)
        self.assertEqual(timestamp_label_to_seconds("1062"), 1062.0)

    def test_mm_ss_labels_convert_to_total_seconds(self) -> None:
        self.assertEqual(timestamp_label_to_seconds("12:04"), 724.0)
        self.assertEqual(timestamp_label_to_seconds("[17:42]"), 1062.0)
        self.assertEqual(timestamp_label_to_seconds("00:17"), 17.0)
        self.assertEqual(timestamp_label_to_seconds("1:02:08"), 3728.0)

    def test_rejects_unrecognized_values(self) -> None:
        with self.assertRaises(ValueError):
            timestamp_label_to_seconds("not-a-time")
        with self.assertRaises(ValueError):
            timestamp_label_to_seconds("")
        with self.assertRaises(TypeError):
            timestamp_label_to_seconds(True)


class ParseRegionsTest(TestCase):
    def test_parses_numeric_and_mmss_start_end(self) -> None:
        raw = """
        [
          {
            "start": 724,
            "end": 785,
            "confidence": 0.95,
            "reason": "Host-read for Acme Widgets",
            "transcript_excerpt": "brought to you by Acme"
          },
          {
            "start": "17:42",
            "end": "[19:05]",
            "confidence": 0.9,
            "reason": "Mid-roll for HeyGen",
            "transcript_excerpt": "heygen dot com slash knowledge"
          }
        ]
        """
        regions = AdDetector._parse_regions(raw)
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0].start, 724.0)
        self.assertEqual(regions[0].end, 785.0)
        self.assertEqual(regions[1].start, 1062.0)
        self.assertEqual(regions[1].end, 1145.0)


class FormatTranscriptTest(TestCase):
    def test_lines_use_ids_and_start_and_end_clocks(self) -> None:
        segments = [
            TranscriptSegment(start=724.0, end=728.0, text="brought to you by Acme"),
            TranscriptSegment(start=3728.0, end=3732.0, text="use code KNOWLEDGE"),
        ]
        text = AdDetector._format_transcript(segments)
        self.assertEqual(
            text,
            "[#1 12:04.0–12:08.0] brought to you by Acme\n"
            "[#2 1:02:08.0–1:02:12.0] use code KNOWLEDGE",
        )


def _collapsed(text: str) -> str:
    return " ".join(text.split())


# Real shows, hosts, and sponsor brands must stay out of the prompts so the
# CLI generalizes across podcasts instead of biasing Gemini toward a few.
NAMED_ENTITIES = (
    "Knowledge Project",
    "Megaphone",
    "Daily Stoic",
    "dailystoic",
    "Ryan Holiday",
    "Tobi",
    "Shopify",
    "HeyGen",
    "heygen",
    "Matic",
    "Apple Oven",
    "BetterHelp",
    "Patreon",
)


class PromptsAreShowAgnosticTest(TestCase):
    def test_no_real_show_host_or_sponsor_names(self) -> None:
        for name, prompt in (
            ("detection", _DETECTION_SYSTEM_PROMPT),
            ("verification", _VERIFICATION_SYSTEM_PROMPT),
        ):
            for entity in NAMED_ENTITIES:
                with self.subTest(prompt=name, entity=entity):
                    self.assertNotIn(entity, prompt)


class DetectionPromptGuidanceTest(TestCase):
    def test_teaches_full_host_read_span_not_brand_stubs(self) -> None:
        prompt = _collapsed(_DETECTION_SYSTEM_PROMPT)
        required = (
            "contiguous commercial pitch",
            "30–180 seconds",
            "we'll be right back",
            "brought to you by",
            "use code",
            "dot com",
            "back to the conversation",
            "when I was at",
            "at least ~20–30s",
            "45–120s+",
            "Do not collapse four sponsors",
            "first_id",
            "last_id",
            "[#ID",
            "Acme Widgets",
            "merch store",
            "transcript_excerpt",
            '{"ads": [...]}',
            "complete episode",
            "every distinct ad break",
            "Do not stop after the first ad",
            "every mid-roll",
        )
        for phrase in required:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)

    def test_example_region_uses_line_ids_not_seconds(self) -> None:
        prompt = _collapsed(_DETECTION_SYSTEM_PROMPT)
        self.assertIn("first_id=40", prompt)
        self.assertIn("last_id=47", prompt)
        self.assertIn("Never convert clocks to seconds", prompt)


class VerificationPromptGuidanceTest(TestCase):
    def test_expands_stubs_recovers_misses_and_rejects_collapsed_midrolls(self) -> None:
        prompt = _collapsed(_VERIFICATION_SYSTEM_PROMPT)
        required = (
            "Expand stub regions",
            "Recover missed full reads",
            "Reject collapsing multiple distinct mid-rolls into one tiny window",
            "jammed into a short time span",
            "several different sponsors",
            '"accept" | "reject" | "adjust"',
            "Never emit start/end",
            "2-line stub",
            "missed",
            "Return ONLY",
        )
        for phrase in required:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)


_WHISPER_ENV = (
    "WHISPER_BACKEND",
    "WHISPER_MODEL",
    "WHISPER_DEVICE",
    "WHISPER_COMPUTE_TYPE",
    "GEMINI_API_KEY",
    "LLM_MODEL",
    "LLM_FALLBACK_MODEL",
    "LLM_TEMPERATURE",
    "LLM_THINKING_LEVEL",
    "DETECT_CHUNK_THRESHOLD_MINUTES",
    "DETECT_CHUNK_THRESHOLD_TOKENS",
    "CHUNK_DURATION_MINUTES",
    "CHUNK_OVERLAP_MINUTES",
)


def _clear_env() -> dict[str, str]:
    saved = {key: os.environ[key] for key in _WHISPER_ENV if key in os.environ}
    for key in _WHISPER_ENV:
        os.environ.pop(key, None)
    return saved


def _restore_env(saved: dict[str, str]) -> None:
    for key in _WHISPER_ENV:
        os.environ.pop(key, None)
    os.environ.update(saved)


class FakeGeminiClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, prompt: str, *, schema=None, call_name: str = "call", json_mode: bool = True):
        self.calls.append(
            {"prompt": prompt, "schema": schema, "call_name": call_name}
        )
        text = self.responses.pop(0)
        return GeminiResult(
            text=text,
            model="gemini-3.5-flash",
            model_version="gemini-3.5-flash",
            usage={"prompt_token_count": 8, "candidates_token_count": 3},
        )


def _make_config(root: Path, **kwargs) -> Config:
    defaults = dict(
        gemini_api_key="test-key",
        output_dir=root / "output",
        cache_dir=root / "cache",
        models_dir=root / "models",
        runs_dir=root / "runs",
        metrics_path=root / "metrics.jsonl",
        verification_pass=False,
        buffer_seconds=0.0,
        min_ad_seconds=0.0,
        max_ad_seconds=10_000.0,
        chunk_duration_minutes=15,
        chunk_overlap_minutes=1,
    )
    defaults.update(kwargs)
    return Config(**defaults)


def _ad_json(first: int, last: int, reason: str = "ad", confidence: float = 0.95) -> str:
    return json.dumps(
        {
            "ads": [
                {
                    "first_id": first,
                    "last_id": last,
                    "confidence": confidence,
                    "reason": reason,
                    "transcript_excerpt": "excerpt",
                }
            ]
        }
    )


class ParseIdPayloadTest(TestCase):
    def test_maps_ids_and_drops_out_of_range_ids(self) -> None:
        segments = [
            TranscriptSegment(start=0.0, end=5.0, text="hello"),
            TranscriptSegment(start=5.0, end=12.0, text="brought to you by acme"),
            TranscriptSegment(start=12.0, end=20.0, text="use code POD"),
        ]
        index = TranscriptIndex(segments)
        raw = json.dumps(
            {
                "ads": [
                    {
                        "first_id": 2,
                        "last_id": 3,
                        "confidence": 0.9,
                        "reason": "Acme",
                    },
                    {
                        "first_id": 90,
                        "last_id": 99,
                        "confidence": 0.9,
                        "reason": "ghost",
                    },
                ]
            }
        )
        regions, decisions = parse_detection_payload(raw, index, stage="test")
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].first_id, 2)
        self.assertEqual(regions[0].last_id, 3)
        self.assertAlmostEqual(regions[0].start, 5.0)
        self.assertAlmostEqual(regions[0].end, 20.0)
        self.assertTrue(any(d.action == "drop" and "bad_ids" in d.flags for d in decisions))


class VerifyPassTest(TestCase):
    def test_accept_reject_adjust_by_id(self) -> None:
        segments = [
            TranscriptSegment(start=float(i * 5), end=float(i * 5 + 5), text=f"line {i}")
            for i in range(1, 9)
        ]
        index = TranscriptIndex(segments)
        proposed, _ = parse_detection_payload(
            json.dumps(
                {
                    "ads": [
                        {"first_id": 1, "last_id": 2, "confidence": 0.9, "reason": "keep"},
                        {"first_id": 3, "last_id": 4, "confidence": 0.9, "reason": "drop me"},
                        {"first_id": 5, "last_id": 5, "confidence": 0.9, "reason": "stub"},
                    ]
                }
            ),
            index,
        )
        raw = json.dumps(
            {
                "reviews": [
                    {"first_id": 1, "last_id": 2, "action": "accept"},
                    {"first_id": 3, "last_id": 4, "action": "reject", "reason": "interview"},
                    {
                        "first_id": 5,
                        "last_id": 5,
                        "action": "adjust",
                        "new_first_id": 5,
                        "new_last_id": 7,
                        "reason": "expanded host-read",
                    },
                ],
                "missed": [
                    {
                        "first_id": 8,
                        "last_id": 8,
                        "confidence": 0.85,
                        "reason": "recovered post-roll",
                    }
                ],
            }
        )
        kept, decisions = apply_verification(raw, proposed, index)
        reasons = {r.reason for r in kept}
        self.assertIn("keep", reasons)
        self.assertNotIn("drop me", reasons)
        expanded = next(r for r in kept if r.first_id == 5)
        self.assertEqual(expanded.last_id, 7)
        self.assertTrue(any(r.first_id == 8 for r in kept))
        actions = {d.action for d in decisions}
        self.assertIn("drop", actions)
        self.assertIn("repair", actions)

    def _index(self, n: int = 8) -> tuple[TranscriptIndex, list]:
        segments = [
            TranscriptSegment(start=float(i * 5), end=float(i * 5 + 5), text=f"line {i}")
            for i in range(1, n + 1)
        ]
        index = TranscriptIndex(segments)
        proposed, _ = parse_detection_payload(
            json.dumps(
                {
                    "ads": [
                        {"first_id": 1, "last_id": 2, "confidence": 0.9, "reason": "A"},
                        {"first_id": 3, "last_id": 4, "confidence": 0.9, "reason": "B"},
                    ]
                }
            ),
            index,
        )
        return index, proposed

    def test_unmatched_explicit_ids_do_not_bind_the_next_region(self) -> None:
        index, proposed = self._index()
        raw = json.dumps(
            {
                "reviews": [
                    {"first_id": 1, "last_id": 2, "action": "reject"},
                    {"first_id": 1, "last_id": 2, "action": "reject"},
                ]
            }
        )
        kept, decisions = apply_verification(raw, proposed, index)
        reasons = {r.reason for r in kept}
        self.assertNotIn("A", reasons)
        self.assertIn("B", reasons)
        self.assertTrue(any("unmatched_review" in d.flags for d in decisions))

    def test_accept_applies_supplied_confidence(self) -> None:
        index, proposed = self._index()
        raw = json.dumps(
            {
                "reviews": [
                    {
                        "first_id": 1,
                        "last_id": 2,
                        "action": "accept",
                        "confidence": 0.55,
                    }
                ]
            }
        )
        kept, _decisions = apply_verification(raw, proposed, index)
        accepted = next(r for r in kept if r.reason == "A")
        untouched = next(r for r in kept if r.reason == "B")
        self.assertAlmostEqual(accepted.confidence, 0.55)
        self.assertAlmostEqual(untouched.confidence, 0.9)

    def test_all_rejects_returns_empty_list_not_failure(self) -> None:
        index, proposed = self._index()
        raw = json.dumps(
            {
                "reviews": [
                    {"first_id": 1, "last_id": 2, "action": "reject"},
                    {"first_id": 3, "last_id": 4, "action": "reject"},
                ]
            }
        )
        kept, decisions = apply_verification(raw, proposed, index)
        self.assertIsNotNone(kept)
        self.assertEqual(kept, [])
        self.assertTrue(any("rejected" in d.flags for d in decisions))

    def test_empty_reviews_still_applies_missed(self) -> None:
        index, proposed = self._index()
        raw = json.dumps(
            {
                "reviews": [],
                "missed": [
                    {
                        "first_id": 8,
                        "last_id": 8,
                        "confidence": 0.8,
                        "reason": "recovered",
                    }
                ],
            }
        )
        kept, _ = apply_verification(raw, proposed, index)
        self.assertIsNotNone(kept)
        reasons = {r.reason for r in kept}
        self.assertIn("A", reasons)
        self.assertIn("B", reasons)
        self.assertIn("recovered", reasons)


class IdPipelineTest(TestCase):
    def setUp(self) -> None:
        self._saved = _clear_env()
        config_mod._config = None
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        config_mod._config = None
        self._tmp.cleanup()
        _restore_env(self._saved)

    def test_detect_ads_maps_ids_and_drops_inverted_times(self) -> None:
        cfg = _make_config(self.root)
        words = [Word("hi", 10.2, 10.8), Word("ad", 18.0, 19.5)]
        segments = [
            TranscriptSegment(start=0.0, end=10.0, text="cold open"),
            TranscriptSegment(start=10.0, end=20.0, text="sponsor pitch", words=words),
            TranscriptSegment(start=20.0, end=30.0, text="back to the show"),
        ]
        fake = FakeGeminiClient(
            [
                json.dumps(
                    {
                        "ads": [
                            {
                                "first_id": 2,
                                "last_id": 2,
                                "confidence": 0.95,
                                "reason": "sponsor",
                            },
                            {
                                "start": 39 * 60,
                                "end": 24.0,
                                "confidence": 0.9,
                                "reason": "inverted leftover",
                            },
                        ]
                    }
                ),
                json.dumps(
                    {
                        "edges": [
                            {"region": 1, "first_word_id": 1, "last_word_id": 2}
                        ]
                    }
                ),
            ]
        )
        detector = AdDetector(config=cfg, client=fake)
        regions = detector.detect_ads(segments)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].first_id, 2)
        self.assertAlmostEqual(regions[0].start, 10.2)
        self.assertAlmostEqual(regions[0].end, 19.5)
        self.assertEqual(fake.calls[0]["call_name"], "detect")
        self.assertEqual(fake.calls[1]["call_name"], "edges")
        self.assertIn("[#2 ", fake.calls[0]["prompt"])
        self.assertIn("FULL EPISODE TRANSCRIPT", fake.calls[0]["prompt"])
        self.assertIn("=== REGION 1 ===", fake.calls[1]["prompt"])
        self.assertIn("[w1 ", fake.calls[1]["prompt"])

    def test_chunk_overlap_merges_touching_id_regions(self) -> None:
        # 16 minutes of 30 s segments → two 15 min chunks with a 1 min overlap.
        segments = [
            TranscriptSegment(
                start=float(i * 30),
                end=float(i * 30 + 30),
                text=f"seg {i}",
            )
            for i in range(32)  # 0–16:00
        ]
        # Overlap window is 14:00–15:00. IDs are 1-based; segment 28 starts at 14:00.
        # Chunk 1 sees 0–15:00 (IDs 1–30), chunk 2 sees 14:00–16:00 (IDs 29–32).
        fake = FakeGeminiClient(
            [
                _ad_json(29, 30, reason="chunk1-tail"),
                _ad_json(30, 32, reason="chunk2-head"),
            ]
        )
        cfg = _make_config(
            self.root,
            detect_chunk_threshold_minutes=0,
            chunk_duration_minutes=15,
            chunk_overlap_minutes=1,
        )
        detector = AdDetector(config=cfg, client=fake)
        regions = detector.detect_ads(segments)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[0]["call_name"], "chunk-1")
        self.assertEqual(fake.calls[1]["call_name"], "chunk-2")
        self.assertIn("TRANSCRIPT EXCERPT", fake.calls[0]["prompt"])
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].first_id, 29)
        self.assertEqual(regions[0].last_id, 32)
        self.assertAlmostEqual(regions[0].start, 14 * 60)
        self.assertAlmostEqual(regions[0].end, 16 * 60)

    def test_episode_under_threshold_uses_one_detect_call(self) -> None:
        # 16 minutes — two 15-minute windows under the old default, one
        # call now that the threshold is 3 hours.
        segments = [
            TranscriptSegment(
                start=float(i * 30),
                end=float(i * 30 + 30),
                text=f"seg {i}",
            )
            for i in range(32)
        ]
        fake = FakeGeminiClient([json.dumps({"ads": []})])
        detector = AdDetector(config=_make_config(self.root), client=fake)
        regions = detector.detect_ads(segments)
        self.assertEqual(regions, [])
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["call_name"], "detect")
        self.assertIn("FULL EPISODE TRANSCRIPT", fake.calls[0]["prompt"])
        self.assertIn("Do not stop after the first ad", fake.calls[0]["prompt"])

    def test_token_threshold_splits_into_overlapping_windows(self) -> None:
        segments = [
            TranscriptSegment(
                start=float(i * 30),
                end=float(i * 30 + 30),
                text=f"seg {i}",
            )
            for i in range(32)
        ]
        fake = FakeGeminiClient(
            [
                _ad_json(29, 30, reason="chunk1-tail"),
                _ad_json(30, 32, reason="chunk2-head"),
            ]
        )
        cfg = _make_config(
            self.root,
            detect_chunk_threshold_minutes=999,
            detect_chunk_threshold_tokens=1,
            chunk_duration_minutes=15,
            chunk_overlap_minutes=1,
        )
        detector = AdDetector(config=cfg, client=fake)
        regions = detector.detect_ads(segments)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual([c["call_name"] for c in fake.calls], ["chunk-1", "chunk-2"])
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].first_id, 29)
        self.assertEqual(regions[0].last_id, 32)


def _three_ad_segments() -> list[TranscriptSegment]:
    """Ten 10 s lines with word timings. Lines 3 and 7 are ads."""
    segments = []
    for line in range(10):
        start = line * 10.0
        words = [
            Word(f"w{line}a", start + 0.5, start + 2.0),
            Word(f"w{line}b", start + 2.0, start + 5.0),
            Word(f"w{line}c", start + 5.0, start + 9.0),
        ]
        segments.append(
            TranscriptSegment(
                start=start, end=start + 10.0, text=f"line {line + 1}", words=words
            )
        )
    return segments


def _two_ad_detect() -> str:
    return json.dumps(
        {
            "ads": [
                {"first_id": 3, "last_id": 3, "confidence": 0.9, "reason": "a"},
                {"first_id": 7, "last_id": 7, "confidence": 0.9, "reason": "b"},
            ]
        }
    )


def _accept_both() -> str:
    return json.dumps(
        {
            "reviews": [
                {"first_id": 3, "last_id": 3, "action": "accept"},
                {"first_id": 7, "last_id": 7, "action": "accept"},
            ]
        }
    )


class BatchedCallCountTest(TestCase):
    """Detect + verify + one batched edge call, however many ads there are."""

    def setUp(self) -> None:
        self._saved = _clear_env()
        config_mod._config = None
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        config_mod._config = None
        self._tmp.cleanup()
        _restore_env(self._saved)

    def _edges_reply(self) -> str:
        # Region 1 = line 3 (words 7-9), region 2 = line 7 (words 19-21).
        return json.dumps(
            {
                "edges": [
                    {"region": 2, "first_word_id": 20, "last_word_id": 21},
                    {"region": 1, "first_word_id": 8, "last_word_id": 9},
                ]
            }
        )

    def test_two_ads_use_three_calls_with_verify_on(self) -> None:
        fake = FakeGeminiClient([_two_ad_detect(), _accept_both(), self._edges_reply()])
        cfg = _make_config(self.root, verification_pass=True)
        detector = AdDetector(config=cfg, client=fake)
        regions = detector.detect_ads(_three_ad_segments())
        self.assertEqual(
            [c["call_name"] for c in fake.calls], ["detect", "verify", "edges"]
        )
        self.assertEqual(len(regions), 2)
        # Replies are matched by region number, not by order.
        # Words 8-9 are 22.0-29.0 s; words 20-21 are 62.0-69.0 s.
        self.assertAlmostEqual(regions[0].start, 22.0)
        self.assertAlmostEqual(regions[0].end, 29.0)
        self.assertAlmostEqual(regions[1].start, 62.0)
        self.assertAlmostEqual(regions[1].end, 69.0)
        summary = detector.gemini_call_summary()
        self.assertEqual(summary["calls"], 3)
        self.assertEqual(summary["by_call"], {"detect": 1, "verify": 1, "edges": 1})

    def test_summary_is_written_to_the_run_log(self) -> None:
        from podclean.runlog import RunLog

        run_log = RunLog.create(self.root / "runs", "t")
        fake = FakeGeminiClient([_two_ad_detect(), _accept_both(), self._edges_reply()])
        cfg = _make_config(self.root, verification_pass=True)
        AdDetector(config=cfg, client=fake, run_log=run_log).detect_ads(
            _three_ad_segments()
        )
        self.assertEqual(run_log.meta["gemini_calls"], 3)
        self.assertEqual(run_log.meta["gemini_requests"], 3)
        self.assertEqual(
            run_log.meta["gemini_calls_by_name"],
            {"detect": 1, "verify": 1, "edges": 1},
        )

    def test_no_ads_is_a_single_call(self) -> None:
        fake = FakeGeminiClient([json.dumps({"ads": []})])
        detector = AdDetector(
            config=_make_config(self.root, verification_pass=True), client=fake
        )
        self.assertEqual(detector.detect_ads(_three_ad_segments()), [])
        self.assertEqual(len(fake.calls), 1)

    def test_all_rejected_skips_the_edge_call(self) -> None:
        reject = json.dumps(
            {
                "reviews": [
                    {"first_id": 3, "last_id": 3, "action": "reject"},
                    {"first_id": 7, "last_id": 7, "action": "reject"},
                ]
            }
        )
        fake = FakeGeminiClient([_two_ad_detect(), reject])
        detector = AdDetector(
            config=_make_config(self.root, verification_pass=True), client=fake
        )
        self.assertEqual(detector.detect_ads(_three_ad_segments()), [])
        self.assertEqual(len(fake.calls), 2)

    def test_one_bad_entry_only_affects_its_own_region(self) -> None:
        reply = json.dumps(
            {
                "edges": [
                    {"region": 1, "first_word_id": 8, "last_word_id": 9},
                    # Word 8 belongs to region 1's list, not region 2's.
                    {"region": 2, "first_word_id": 8, "last_word_id": 21},
                ]
            }
        )
        fake = FakeGeminiClient([_two_ad_detect(), _accept_both(), reply])
        detector = AdDetector(
            config=_make_config(self.root, verification_pass=True), client=fake
        )
        regions = detector.detect_ads(_three_ad_segments())
        self.assertAlmostEqual(regions[0].start, 22.0)
        # Region 2 keeps its line bounds (first and last word of line 7).
        self.assertAlmostEqual(regions[1].start, 60.5)
        self.assertAlmostEqual(regions[1].end, 69.0)

    def test_unparseable_batch_reply_keeps_line_bounds(self) -> None:
        fake = FakeGeminiClient([_two_ad_detect(), _accept_both(), "not json"])
        detector = AdDetector(
            config=_make_config(self.root, verification_pass=True), client=fake
        )
        regions = detector.detect_ads(_three_ad_segments())
        self.assertEqual(len(regions), 2)
        self.assertAlmostEqual(regions[0].start, 20.5)
        self.assertAlmostEqual(regions[0].end, 29.0)

    def test_per_region_mode_keeps_the_old_one_call_per_ad_path(self) -> None:
        fake = FakeGeminiClient(
            [
                _two_ad_detect(),
                _accept_both(),
                json.dumps({"first_word_id": 8, "last_word_id": 9}),
                json.dumps({"first_word_id": 20, "last_word_id": 21}),
            ]
        )
        cfg = _make_config(
            self.root, verification_pass=True, edge_refine_mode="per-region"
        )
        detector = AdDetector(config=cfg, client=fake)
        regions = detector.detect_ads(_three_ad_segments())
        self.assertEqual(
            [c["call_name"] for c in fake.calls],
            ["detect", "verify", "edge-1", "edge-2"],
        )
        self.assertAlmostEqual(regions[1].start, 62.0)
        self.assertEqual(detector.gemini_call_summary()["calls"], 4)

    def test_batch_and_per_region_give_the_same_regions(self) -> None:
        batch = AdDetector(
            config=_make_config(self.root, verification_pass=True),
            client=FakeGeminiClient(
                [_two_ad_detect(), _accept_both(), self._edges_reply()]
            ),
        ).detect_ads(_three_ad_segments())
        legacy = AdDetector(
            config=_make_config(
                self.root, verification_pass=True, edge_refine_mode="per-region"
            ),
            client=FakeGeminiClient(
                [
                    _two_ad_detect(),
                    _accept_both(),
                    json.dumps({"first_word_id": 8, "last_word_id": 9}),
                    json.dumps({"first_word_id": 20, "last_word_id": 21}),
                ]
            ),
        ).detect_ads(_three_ad_segments())
        self.assertEqual([r.to_dict() for r in batch], [r.to_dict() for r in legacy])


class TokenEstimateTest(TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(estimate_prompt_tokens(""), 0)

    def test_four_characters_count_as_one_token(self) -> None:
        self.assertEqual(estimate_prompt_tokens("abcd"), 1)
        self.assertEqual(estimate_prompt_tokens("abcde"), 2)

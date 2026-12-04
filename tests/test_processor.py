"""Cutter tests: inverted regions must not duplicate the tail."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from podclean import config as config_mod
from podclean.config import Config
from podclean.models import AdRegion
from podclean.processor import AudioProcessor, _merge_ad_regions

try:
    from pydub import AudioSegment
    from pydub.generators import Sine
except ImportError:  # pragma: no cover - missing extra in some envs
    AudioSegment = None  # type: ignore[assignment]
    Sine = None  # type: ignore[assignment]


_WHISPER_ENV = (
    "WHISPER_BACKEND",
    "WHISPER_MODEL",
    "WHISPER_DEVICE",
    "WHISPER_COMPUTE_TYPE",
    "GEMINI_API_KEY",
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


class DuplicateTailTest(TestCase):
    def setUp(self) -> None:
        if AudioSegment is None or Sine is None:
            self.skipTest("pydub is not installed")
        self._saved = _clear_env()
        config_mod._config = None
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = Config(
            gemini_api_key="test-key",
            output_dir=self.root / "output",
            cache_dir=self.root / "cache",
            models_dir=self.root / "models",
            runs_dir=self.root / "runs",
            metrics_path=self.root / "metrics.jsonl",
            output_format="wav",
            crossfade_ms=300,
            fade_in_ms=0,
            fade_out_ms=0,
            buffer_seconds=0.0,
        )

    def tearDown(self) -> None:
        config_mod._config = None
        self._tmp.cleanup()
        _restore_env(self._saved)

    def _write_tone(self, duration_ms: int = 5000) -> Path:
        audio = Sine(440).to_audio_segment(duration=duration_ms)
        path = self.root / "episode.wav"
        audio.export(str(path), format="wav")
        return path

    def test_extract_skips_inverted_after_clamp_without_duplicating_tail(self) -> None:
        """Low-level cutter guard: inverted start/end must not append the last 1 s."""
        audio = Sine(440).to_audio_segment(duration=5000)
        processor = AudioProcessor(config=self.cfg)
        inverted = AdRegion(start=10.0, end=4.0, confidence=0.9, reason="bad")
        segs = processor._extract_segments(audio, [inverted])
        joined = processor._stitch_segments(segs)
        self.assertLessEqual(len(joined), len(audio) + 50)
        self.assertGreaterEqual(len(joined), len(audio) - 50)

    def test_inverted_region_does_not_duplicate_tail(self) -> None:
        path = self._write_tone(5000)
        original_ms = len(AudioSegment.from_file(str(path)))
        # Same shape as Dec 2: start past EOF, end 1 s before EOF.
        inverted = AdRegion(
            start=39 * 60,
            end=4.0,
            confidence=0.9,
            reason="Mid-roll ad break / sponsor message for Lowe's",
        )
        processor = AudioProcessor(config=self.cfg)
        result = processor.process(path, [inverted], output_path=self.root / "out.wav")
        cleaned = AudioSegment.from_file(result.output_path)
        # Old bug: whole file kept, then last ~1 s appended (with 300 ms crossfade
        # that still left the output ~700 ms longer than the source).
        self.assertLessEqual(len(cleaned), original_ms + 50)
        self.assertGreaterEqual(len(cleaned), original_ms - 50)
        self.assertEqual(result.ads_removed, 0)

    def test_valid_midroll_is_still_removed(self) -> None:
        path = self._write_tone(5000)
        ad = AdRegion(start=1.0, end=2.0, confidence=0.95, reason="mid-roll")
        processor = AudioProcessor(config=self.cfg)
        result = processor.process(path, [ad], output_path=self.root / "cut.wav")
        cleaned = AudioSegment.from_file(result.output_path)
        original_ms = 5000
        # 1 s removed, plus up to 300 ms crossfade consumed at the join.
        self.assertLess(len(cleaned), original_ms - 500)
        self.assertGreater(len(cleaned), original_ms - 1600)
        self.assertEqual(result.ads_removed, 1)


class MergeSlackTest(TestCase):
    def test_buffer_is_adjacency_slack_not_endpoint_padding(self) -> None:
        merged = _merge_ad_regions(
            [AdRegion(start=1.0, end=2.0, confidence=0.9, reason="mid")],
            buffer_seconds=0.5,
            duration=10.0,
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start, 1.0)
        self.assertEqual(merged[0].end, 2.0)

    def test_nearby_regions_merge_without_expanding_outer_edges(self) -> None:
        merged = _merge_ad_regions(
            [
                AdRegion(start=1.0, end=2.0, confidence=0.9, reason="a"),
                AdRegion(start=2.3, end=3.0, confidence=0.9, reason="b"),
            ],
            buffer_seconds=0.5,
            duration=10.0,
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start, 1.0)
        self.assertEqual(merged[0].end, 3.0)

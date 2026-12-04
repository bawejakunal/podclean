"""Word-edge refinement, silence snapping, and splice crossfade."""

from __future__ import annotations

import json
from unittest import TestCase

from podclean.config import Config
from podclean.edges import (
    WordIndex,
    apply_word_refinement,
    format_word_window,
    snap_time,
)
from podclean.models import AdRegion, TranscriptSegment, Word
from podclean.processor import AudioProcessor

try:
    from pydub import AudioSegment
    from pydub.generators import Sine
except ImportError:  # pragma: no cover
    AudioSegment = None  # type: ignore[assignment]
    Sine = None  # type: ignore[assignment]


def _mixed_line() -> tuple[WordIndex, AdRegion]:
    """One line: sponsor words, then the show's first words."""
    words = [
        Word("Shop", 58.0, 58.4),
        Word("American", 58.4, 58.9),
        Word("Apparel", 58.9, 59.3),
        Word("Welcome", 59.3, 59.8),
        Word("back", 59.8, 60.2),
    ]
    segment = TranscriptSegment(
        start=58.0,
        end=60.2,
        text="Shop American Apparel Welcome back",
        words=words,
    )
    index = WordIndex([segment])
    region = AdRegion(
        start=58.0,
        end=60.2,
        confidence=0.9,
        reason="Airbnb",
        first_id=1,
        last_id=1,
    )
    return index, region


class WordRefinementTest(TestCase):
    def test_same_line_stops_before_the_show(self) -> None:
        index, region = _mixed_line()
        window = index.window_for_lines(1, 1)
        raw = json.dumps({"first_word_id": 1, "last_word_id": 3})
        updated, decision = apply_word_refinement(raw, region, window, index)
        self.assertAlmostEqual(updated.start, 58.0)
        self.assertAlmostEqual(updated.end, 59.3)
        self.assertLess(updated.end, 60.2)
        self.assertEqual(updated.last_word_id, 3)
        self.assertIn("word_edge", decision.flags)
        # Snap must not walk into "Welcome".
        self.assertAlmostEqual(updated.end_snap_lo, 59.3)
        self.assertLessEqual(updated.end_snap_hi, 59.3)

    def test_invalid_word_ids_keep_line_bounds(self) -> None:
        index, region = _mixed_line()
        window = index.window_for_lines(1, 1)
        raw = json.dumps({"first_word_id": 90, "last_word_id": 99})
        updated, decision = apply_word_refinement(raw, region, window, index)
        self.assertAlmostEqual(updated.start, region.start)
        self.assertAlmostEqual(updated.end, region.end)
        self.assertIn("word_edge_fallback", decision.flags)
        self.assertIsNone(updated.first_word_id)

    def test_window_shows_word_indexes(self) -> None:
        index, _region = _mixed_line()
        text = format_word_window(index.window_for_lines(1, 1, context_words=0))
        self.assertIn("[w3 line 1 ", text)
        self.assertIn("Apparel", text)
        self.assertNotIn("start", text.lower())


class SilenceSnapTest(TestCase):
    def setUp(self) -> None:
        if AudioSegment is None or Sine is None:
            self.skipTest("pydub is not installed")

    def test_pulls_a_mid_word_cut_back_to_the_gap(self) -> None:
        # 0.4s show tone, 0.3s silence, 0.5s ad tone.
        show = Sine(440).to_audio_segment(duration=400)
        gap = AudioSegment.silent(duration=300)
        ad = Sine(880).to_audio_segment(duration=500)
        audio = show + gap + ad
        # Cut landed 150ms inside the ad word. Legal gap is the silence
        # before that word, and must not enter the show tone.
        snapped = snap_time(
            audio,
            edge_s=0.85,
            hard_lo=0.4,
            hard_hi=0.7,
            radius_s=1.0,
        )
        self.assertGreaterEqual(snapped, 0.4)
        self.assertLessEqual(snapped, 0.7)
        self.assertGreater(snapped, 0.6)

    def test_does_not_enter_a_neighboring_show_word(self) -> None:
        # The only deep silence is inside the show word. The legal window
        # starts at the end of that word.
        show_silence = AudioSegment.silent(duration=500)
        gap = AudioSegment.silent(duration=300)
        ad = Sine(880).to_audio_segment(duration=400)
        audio = show_silence + gap + ad
        snapped = snap_time(
            audio,
            edge_s=0.2,
            hard_lo=0.5,
            hard_hi=0.8,
            radius_s=1.0,
        )
        self.assertGreaterEqual(snapped, 0.5)
        self.assertLessEqual(snapped, 0.8)

    def test_overlapping_word_bounds_stay_put(self) -> None:
        audio = AudioSegment.silent(duration=1000)
        snapped = snap_time(
            audio,
            edge_s=0.4,
            hard_lo=0.5,
            hard_hi=0.3,
            radius_s=1.0,
        )
        self.assertAlmostEqual(snapped, 0.4)


class MergeWordMetadataTest(TestCase):
    def test_nested_region_keeps_the_outer_end_word(self) -> None:
        outer = AdRegion(
            start=0.0,
            end=20.0,
            confidence=0.9,
            reason="outer",
            first_word_id=1,
            last_word_id=9,
            start_snap_lo=0.0,
            start_snap_hi=0.2,
            end_snap_lo=19.0,
            end_snap_hi=20.0,
        )
        inner = AdRegion(
            start=5.0,
            end=8.0,
            confidence=0.8,
            reason="inner",
            first_word_id=3,
            last_word_id=4,
            start_snap_lo=4.5,
            start_snap_hi=5.0,
            end_snap_lo=7.5,
            end_snap_hi=8.0,
        )
        merged = inner.merge(outer)
        self.assertEqual(merged.end, 20.0)
        self.assertEqual(merged.first_word_id, 1)
        self.assertEqual(merged.last_word_id, 9)
        self.assertEqual(merged.end_snap_lo, 19.0)
        self.assertEqual(merged.end_snap_hi, 20.0)


class CrossfadeDefaultTest(TestCase):
    def setUp(self) -> None:
        if AudioSegment is None or Sine is None:
            self.skipTest("pydub is not installed")

    def test_eighty_ms_crossfade_shortens_the_join_by_eighty_ms(self) -> None:
        left = Sine(440).to_audio_segment(duration=1000)
        right = Sine(880).to_audio_segment(duration=1000)
        cfg = Config(
            gemini_api_key="k",
            crossfade_ms=80,
            fade_in_ms=0,
            fade_out_ms=0,
        )
        joined = AudioProcessor(config=cfg)._stitch_segments([left, right])
        self.assertEqual(len(joined), 1920)

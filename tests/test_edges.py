"""Word-edge refinement, silence snapping, and splice crossfade."""

from __future__ import annotations

import json
from unittest import TestCase

from podclean.config import Config
from podclean.edges import (
    WordIndex,
    apply_batch_word_refinement,
    apply_word_refinement,
    format_edge_batch,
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


def _two_lines() -> tuple[WordIndex, list[AdRegion]]:
    """Line 1 = words 1-3 (ad), line 2 = words 4-6 (show), line 3 = words 7-9 (ad)."""
    segments = []
    for line in range(3):
        base = line * 10.0
        words = [
            Word(f"x{line}{n}", base + n * 3.0, base + n * 3.0 + 3.0)
            for n in range(3)
        ]
        segments.append(
            TranscriptSegment(start=base, end=base + 9.0, text="t", words=words)
        )
    index = WordIndex(segments)
    regions = [
        AdRegion(start=0.0, end=9.0, confidence=0.9, reason="a", first_id=1, last_id=1),
        AdRegion(start=20.0, end=29.0, confidence=0.9, reason="b", first_id=3, last_id=3),
    ]
    return index, regions


class BatchWordRefinementTest(TestCase):
    def _windows(self, index, regions):
        return [
            index.window_for_lines(r.first_id, r.last_id, context_words=0)
            for r in regions
        ]

    def test_each_region_gets_its_own_word_ids(self) -> None:
        index, regions = _two_lines()
        windows = self._windows(index, regions)
        raw = json.dumps(
            {
                "edges": [
                    {"region": 1, "first_word_id": 2, "last_word_id": 3},
                    {"region": 2, "first_word_id": 7, "last_word_id": 8},
                ]
            }
        )
        out = apply_batch_word_refinement(raw, regions, windows, index)
        self.assertEqual([r.first_word_id for r, _ in out], [2, 7])
        self.assertEqual([r.last_word_id for r, _ in out], [3, 8])
        self.assertTrue(all("word_edge" in d.flags for _, d in out))

    def test_reply_order_does_not_matter(self) -> None:
        index, regions = _two_lines()
        raw = json.dumps(
            {
                "edges": [
                    {"region": 2, "first_word_id": 7, "last_word_id": 8},
                    {"region": 1, "first_word_id": 2, "last_word_id": 3},
                ]
            }
        )
        out = apply_batch_word_refinement(
            raw, regions, self._windows(index, regions), index
        )
        self.assertEqual([r.first_word_id for r, _ in out], [2, 7])

    def test_missing_entry_falls_back_only_for_that_region(self) -> None:
        index, regions = _two_lines()
        raw = json.dumps(
            {"edges": [{"region": 1, "first_word_id": 2, "last_word_id": 3}]}
        )
        out = apply_batch_word_refinement(
            raw, regions, self._windows(index, regions), index
        )
        self.assertEqual(out[0][0].first_word_id, 2)
        self.assertIsNone(out[1][0].first_word_id)
        self.assertIn("word_edge_fallback", out[1][1].flags)
        self.assertAlmostEqual(out[1][0].start, 20.0)

    def test_word_id_from_another_region_is_rejected(self) -> None:
        index, regions = _two_lines()
        raw = json.dumps(
            {
                "edges": [
                    {"region": 1, "first_word_id": 7, "last_word_id": 8},
                    {"region": 2, "first_word_id": 7, "last_word_id": 8},
                ]
            }
        )
        out = apply_batch_word_refinement(
            raw, regions, self._windows(index, regions), index
        )
        self.assertIsNone(out[0][0].first_word_id)
        self.assertEqual(out[1][0].first_word_id, 7)

    def test_unparseable_or_wrong_shape_keeps_all_line_bounds(self) -> None:
        index, regions = _two_lines()
        windows = self._windows(index, regions)
        for raw in ("", "nope", json.dumps({"edges": "x"}), json.dumps([1])):
            out = apply_batch_word_refinement(raw, regions, windows, index)
            self.assertEqual(len(out), 2)
            self.assertTrue(all(r.first_word_id is None for r, _ in out), raw)

    def test_regions_without_numbers_match_by_position_when_counts_agree(self) -> None:
        index, regions = _two_lines()
        raw = json.dumps(
            {
                "edges": [
                    {"first_word_id": 2, "last_word_id": 3},
                    {"first_word_id": 7, "last_word_id": 8},
                ]
            }
        )
        out = apply_batch_word_refinement(
            raw, regions, self._windows(index, regions), index
        )
        self.assertEqual([r.first_word_id for r, _ in out], [2, 7])

    def test_prompt_labels_regions(self) -> None:
        index, regions = _two_lines()
        text = format_edge_batch(list(enumerate(self._windows(index, regions), 1)))
        self.assertIn("=== REGION 1 ===", text)
        self.assertIn("=== REGION 2 ===", text)
        self.assertIn("[w7 line 3 ", text)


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

"""Tests for ID-based transcript formatting and mapping."""

from __future__ import annotations

from unittest import TestCase

from podclean.models import TranscriptSegment, Word
from podclean.transcript import TranscriptIndex, word_bounded_end, word_bounded_start


def _seg(
    start: float,
    end: float,
    text: str,
    words: list[tuple[str, float, float]] | None = None,
) -> TranscriptSegment:
    word_objs = [
        Word(text=w, start=s, end=e) for w, s, e in (words or [])
    ]
    return TranscriptSegment(start=start, end=end, text=text, words=word_objs)


class TranscriptIndexTest(TestCase):
    def setUp(self) -> None:
        self.segments = [
            _seg(
                40.0,
                51.2,
                "find out how much at airbnb.com slash host",
                [("find", 40.1, 40.4), ("host", 50.0, 51.0)],
            ),
            _seg(51.2, 55.0, "today we are talking about"),
            _seg(
                157.0,
                194.5,
                "this episode is brought to you by acme",
                [("this", 157.2, 157.5), ("acme", 193.8, 194.1)],
            ),
        ]
        self.index = TranscriptIndex(self.segments)

    def test_format_includes_id_and_start_and_end(self) -> None:
        text = self.index.format()
        self.assertIn("[#1 00:40.1–00:51.0]", text)
        self.assertIn("[#2 00:51.2–00:55.0]", text)
        self.assertIn("[#3 02:37.2–03:14.1]", text)

    def test_maps_ids_to_word_bounded_times(self) -> None:
        region, flags = self.index.region_from_ids(1, 1, reason="Airbnb")
        self.assertEqual(flags, [])
        self.assertEqual(region.first_id, 1)
        self.assertEqual(region.last_id, 1)
        self.assertAlmostEqual(region.start, 40.1)
        self.assertAlmostEqual(region.end, 51.0)

    def test_swaps_inverted_ids(self) -> None:
        region, flags = self.index.region_from_ids(3, 1)
        self.assertIn("ids_swapped", flags)
        self.assertEqual(region.first_id, 1)
        self.assertEqual(region.last_id, 3)
        self.assertLess(region.start, region.end)

    def test_rejects_ids_completely_outside_range(self) -> None:
        with self.assertRaises(ValueError):
            self.index.region_from_ids(90, 99)

    def test_clamps_last_id_past_end(self) -> None:
        region, flags = self.index.region_from_ids(2, 99)
        self.assertIn("last_id_clamped", flags)
        self.assertEqual(region.last_id, 3)

    def test_word_bounds_fall_back_to_segment_when_no_words(self) -> None:
        seg = self.segments[1]
        self.assertEqual(word_bounded_start(seg), 51.2)
        self.assertEqual(word_bounded_end(seg), 55.0)

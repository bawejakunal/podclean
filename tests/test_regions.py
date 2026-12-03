"""Tests for region validation, repair, and merge."""

from __future__ import annotations

import math
from unittest import TestCase

from podclean.models import AdRegion
from podclean.regions import merge_regions, sanitize_regions
from podclean.timing import fmt_clock, fmt_duration


def _ad(start: float, end: float, reason: str = "ad", confidence: float = 0.9) -> AdRegion:
    return AdRegion(start=start, end=end, confidence=confidence, reason=reason)


class SanitizeRegionsTest(TestCase):
    def test_drops_inverted_dec2_region(self) -> None:
        # Logged Dec 2: 39:00 → 24:23 on a 24:24 episode.
        duration = 24 * 60 + 24
        inverted = _ad(39 * 60, 24 * 60 + 23, reason="Lowe's")
        kept, decisions = sanitize_regions(
            [inverted], duration, min_seconds=None, max_seconds=None, warn=False
        )
        self.assertEqual(kept, [])
        self.assertEqual(decisions[0].action, "drop")
        self.assertIn("inverted", decisions[0].flags)

    def test_drops_inverted_dec3_region(self) -> None:
        duration = 13 * 60 + 56
        inverted = _ad(21 * 60 + 47, 13 * 60 + 55, reason="Google Workspace")
        kept, decisions = sanitize_regions(
            [inverted], duration, min_seconds=None, max_seconds=None, warn=False
        )
        self.assertEqual(kept, [])
        self.assertIn("inverted", decisions[0].flags)

    def test_drops_nan_and_inf(self) -> None:
        duration = 100.0
        regions = [
            _ad(float("nan"), 20.0),
            _ad(10.0, float("inf")),
            _ad(5.0, 15.0, reason="ok"),
        ]
        kept, decisions = sanitize_regions(
            regions, duration, min_seconds=None, max_seconds=None, warn=False
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].reason, "ok")
        self.assertEqual(sum(1 for d in decisions if d.action == "drop"), 2)
        self.assertTrue(math.isnan(regions[0].start))

    def test_clamps_out_of_range_end_and_negative_start(self) -> None:
        duration = 50.0
        regions = [_ad(-2.0, 55.0, reason="clamp me")]
        kept, decisions = sanitize_regions(
            regions, duration, min_seconds=None, max_seconds=None, warn=False
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].start, 0.0)
        self.assertEqual(kept[0].end, 50.0)
        self.assertEqual(decisions[0].action, "repair")
        self.assertIn("start_clamped", decisions[0].flags)
        self.assertIn("end_clamped", decisions[0].flags)

    def test_drops_start_past_duration(self) -> None:
        kept, decisions = sanitize_regions(
            [_ad(90.0, 95.0)],
            60.0,
            min_seconds=None,
            max_seconds=None,
            warn=False,
        )
        self.assertEqual(kept, [])
        self.assertIn("out_of_range", decisions[0].flags)

    def test_drops_too_short_and_too_long_when_bounds_set(self) -> None:
        duration = 400.0
        short = _ad(10.0, 14.0, reason="stub")
        long = _ad(20.0, 340.0, reason="unit error")
        ok = _ad(350.0, 380.0, reason="host-read")
        kept, decisions = sanitize_regions(
            [short, long, ok],
            duration,
            min_seconds=10.0,
            max_seconds=300.0,
            warn=False,
        )
        self.assertEqual([r.reason for r in kept], ["host-read"])
        flags = {f for d in decisions for f in d.flags}
        self.assertIn("too_short", flags)
        self.assertIn("too_long", flags)

    def test_length_bounds_can_be_skipped_before_verify(self) -> None:
        stub = _ad(1.0, 3.0, reason="stub")
        kept, _ = sanitize_regions(
            [stub], 100.0, min_seconds=None, max_seconds=None, warn=False
        )
        self.assertEqual(len(kept), 1)


class MergeRegionsTest(TestCase):
    def test_merges_touching_and_overlapping_chunk_windows(self) -> None:
        a = _ad(12 * 60 + 44, 15 * 60, reason="chunk1")
        b = _ad(15 * 60, 15 * 60 + 16, reason="chunk2")  # touches at 15:00
        c = _ad(14 * 60, 15 * 60 + 10, reason="overlap")
        merged = merge_regions([a, b, c])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start, 12 * 60 + 44)
        self.assertEqual(merged[0].end, 15 * 60 + 16)

    def test_keeps_separated_regions(self) -> None:
        merged = merge_regions([_ad(0, 10), _ad(20, 30)])
        self.assertEqual(len(merged), 2)


class FmtDurationTest(TestCase):
    def test_negative_duration_keeps_sign(self) -> None:
        # -813 used to render as "46m 27s" via broken divmod on negatives.
        text = fmt_duration(11 + 53 - 877)
        self.assertTrue(text.startswith("-"))
        self.assertNotEqual(text, "46m 27s")


class FmtClockTest(TestCase):
    def test_rounds_tenths_before_splitting(self) -> None:
        self.assertEqual(fmt_clock(59.99), "01:00.0")
        self.assertEqual(fmt_clock(3599.99), "1:00:00.0")

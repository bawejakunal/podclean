"""Validate, repair, and merge ad regions.

Invalid regions (inverted, out of range, NaN) must never reach the cutter.
Repair is conservative: clamp times that are slightly out of range; drop
regions whose times are inverted or otherwise unusable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rich.console import Console

from podclean.models import AdRegion
from podclean.timing import fmt_clock, fmt_duration

console = Console()

DEFAULT_MIN_AD_SECONDS = 10.0
DEFAULT_MAX_AD_SECONDS = 300.0


@dataclass
class RegionDecision:
    """One keep / repair / drop decision for an ad region."""

    action: str  # keep, repair, drop
    reason: str
    stage: str
    original: dict
    region: AdRegion | None = None
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "reason": self.reason,
            "stage": self.stage,
            "flags": self.flags,
            "original": self.original,
            "region": self.region.to_dict() if self.region is not None else None,
        }


def is_bad_number(value: object) -> bool:
    """Return True if *value* is not a finite real number."""
    try:
        return not math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return True


def _snapshot(region: AdRegion) -> dict:
    try:
        return region.to_dict()
    except Exception:
        return {
            "start": getattr(region, "start", None),
            "end": getattr(region, "end", None),
            "reason": getattr(region, "reason", ""),
        }


def sanitize_regions(
    regions: list[AdRegion],
    duration: float,
    *,
    stage: str = "sanitize",
    min_seconds: float | None = DEFAULT_MIN_AD_SECONDS,
    max_seconds: float | None = DEFAULT_MAX_AD_SECONDS,
    warn: bool = True,
) -> tuple[list[AdRegion], list[RegionDecision]]:
    """Drop or repair invalid regions against *duration* (episode seconds).

    Policy
    ------
    - NaN / Inf start or end → drop.
    - ``start >= end`` (inverted or empty) → drop. Swapping is not attempted;
      inverted times from the LLM are not a reliable pair.
    - ``start < 0`` → clamp to 0 (repair).
    - ``end > duration`` → clamp to *duration* (repair).
    - ``start >= duration`` after clamp → drop (nothing to cut).
    - After clamp, empty/inverted → drop.
    - Length ``< min_seconds`` or ``> max_seconds`` → drop (when those
      bounds are not ``None``). Length bounds should be applied *after*
      the verify pass so short stubs can still be expanded.
    """
    kept: list[AdRegion] = []
    decisions: list[RegionDecision] = []

    if is_bad_number(duration) or duration < 0:
        duration = 0.0

    for region in regions:
        original = _snapshot(region)
        flags: list[str] = []
        notes: list[str] = []
        action = "keep"

        start = region.start
        end = region.end

        if is_bad_number(start) or is_bad_number(end):
            flags.append("nan")
            decision = RegionDecision(
                action="drop",
                reason="non-finite start or end",
                stage=stage,
                original=original,
                flags=flags,
            )
            decisions.append(decision)
            _warn_decision(decision, warn)
            continue

        start = float(start)
        end = float(end)

        if start >= end:
            flags.append("inverted")
            decision = RegionDecision(
                action="drop",
                reason=(
                    f"inverted or empty region "
                    f"{fmt_clock(start, tenths=False)} → "
                    f"{fmt_clock(end, tenths=False)} "
                    f"({fmt_duration(end - start)})"
                ),
                stage=stage,
                original=original,
                flags=flags,
            )
            decisions.append(decision)
            _warn_decision(decision, warn)
            continue

        if start < 0:
            flags.append("start_clamped")
            notes.append(f"start {start:.3f} clamped to 0")
            start = 0.0
            action = "repair"

        if end > duration:
            flags.append("end_clamped")
            notes.append(f"end {end:.3f} clamped to duration {duration:.3f}")
            end = duration
            action = "repair"

        if start >= duration:
            flags.append("out_of_range")
            decision = RegionDecision(
                action="drop",
                reason=f"start {start:.3f}s is at or past duration {duration:.3f}s",
                stage=stage,
                original=original,
                flags=flags,
            )
            decisions.append(decision)
            _warn_decision(decision, warn)
            continue

        if start >= end:
            flags.append("empty_after_clamp")
            decision = RegionDecision(
                action="drop",
                reason="region empty after clamping to audio bounds",
                stage=stage,
                original=original,
                flags=flags,
            )
            decisions.append(decision)
            _warn_decision(decision, warn)
            continue

        length = end - start
        if min_seconds is not None and length < min_seconds:
            flags.append("too_short")
            decision = RegionDecision(
                action="drop",
                reason=f"duration {length:.1f}s below minimum {min_seconds:.0f}s",
                stage=stage,
                original=original,
                flags=flags,
            )
            decisions.append(decision)
            _warn_decision(decision, warn)
            continue

        if max_seconds is not None and length > max_seconds:
            flags.append("too_long")
            decision = RegionDecision(
                action="drop",
                reason=f"duration {length:.1f}s above maximum {max_seconds:.0f}s",
                stage=stage,
                original=original,
                flags=flags,
            )
            decisions.append(decision)
            _warn_decision(decision, warn)
            continue

        repaired = AdRegion(
            start=start,
            end=end,
            confidence=region.confidence,
            reason=region.reason,
            transcript_excerpt=region.transcript_excerpt,
            first_id=region.first_id,
            last_id=region.last_id,
        )
        decision = RegionDecision(
            action=action,
            reason="; ".join(notes) if notes else "valid",
            stage=stage,
            original=original,
            region=repaired,
            flags=flags,
        )
        decisions.append(decision)
        if action == "repair" and warn:
            _warn_decision(decision, warn)
        kept.append(repaired)

    return kept, decisions


def merge_regions(regions: list[AdRegion]) -> list[AdRegion]:
    """Merge overlapping or touching regions (inclusive endpoints).

    Two regions that meet exactly at a point (``prev.end == next.start``)
    are merged, which is what overlapping chunk detections need.
    """
    if not regions:
        return []

    sorted_regions = sorted(regions, key=lambda r: (r.start, r.end))
    merged: list[AdRegion] = [sorted_regions[0]]

    for current in sorted_regions[1:]:
        prev = merged[-1]
        if current.start <= prev.end:
            merged[-1] = prev.merge(current)
        else:
            merged.append(current)

    return merged


def _warn_decision(decision: RegionDecision, warn: bool) -> None:
    if not warn:
        return
    style = "yellow" if decision.action != "keep" else "dim"
    console.print(
        f"[{style}]Region {decision.action}[/{style}] "
        f"({decision.stage}): {decision.reason}"
    )

"""Numbered transcript lines and ID → time mapping."""

from __future__ import annotations

from dataclasses import dataclass

from podclean.models import AdRegion, TranscriptSegment
from podclean.timing import fmt_clock


def word_bounded_start(segment: TranscriptSegment) -> float:
    """Return the earliest usable start time for *segment*.

    Word timestamps, when present, are tighter than the segment envelope.
    """
    if segment.words:
        starts = [w.start for w in segment.words if _finite(w.start)]
        if starts:
            return min(starts)
    return segment.start


def word_bounded_end(segment: TranscriptSegment) -> float:
    """Return the latest usable end time for *segment*."""
    if segment.words:
        ends = [w.end for w in segment.words if _finite(w.end)]
        if ends:
            return max(ends)
    return segment.end


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


@dataclass(frozen=True)
class TranscriptIndex:
    """1-based line IDs over an episode transcript.

    IDs are stable for the whole episode so chunk detection and the verify
    pass share the same numbering.  The LLM never emits seconds; code maps
    ``first_id`` / ``last_id`` back to word-bounded times.
    """

    segments: list[TranscriptSegment]

    def __len__(self) -> int:
        return len(self.segments)

    def line_id(self, index: int) -> int:
        """Convert a 0-based list index to a 1-based line ID."""
        return index + 1

    def segment_for(self, line_id: int) -> TranscriptSegment | None:
        if 1 <= line_id <= len(self.segments):
            return self.segments[line_id - 1]
        return None

    def format_line(self, index: int) -> str:
        segment = self.segments[index]
        start = word_bounded_start(segment)
        end = word_bounded_end(segment)
        return (
            f"[#{self.line_id(index)} {fmt_clock(start)}–{fmt_clock(end)}] "
            f"{segment.text.strip()}"
        )

    def format(self, segments: list[TranscriptSegment] | None = None) -> str:
        """Render *segments* (or the full transcript) with IDs and time spans."""
        if segments is None:
            indexes = range(len(self.segments))
        else:
            wanted = {id(s) for s in segments}
            indexes = [i for i, s in enumerate(self.segments) if id(s) in wanted]
            # Fall back to identity-by-times if the caller passed copies
            if not indexes and segments:
                by_span = {
                    (s.start, s.end, s.text): i for i, s in enumerate(self.segments)
                }
                indexes = [
                    by_span[key]
                    for s in segments
                    if (key := (s.start, s.end, s.text)) in by_span
                ]
        return "\n".join(self.format_line(i) for i in indexes)

    def resolve_ids(self, first_id: int, last_id: int) -> tuple[int, int, list[str]]:
        """Clamp / swap IDs into range.  Returns ``(first, last, flags)``.

        Raises ``ValueError`` if the pair cannot be mapped onto any line.
        """
        flags: list[str] = []
        n = len(self.segments)
        if n == 0:
            raise ValueError("empty transcript")

        try:
            first = int(first_id)
            last = int(last_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-integer line IDs: {first_id!r}, {last_id!r}") from exc

        if first > last:
            first, last = last, first
            flags.append("ids_swapped")

        if last < 1 or first > n:
            raise ValueError(f"IDs #{first}–#{last} lie outside 1–{n}")

        if first < 1:
            flags.append("first_id_clamped")
            first = 1
        if last > n:
            flags.append("last_id_clamped")
            last = n
        return first, last, flags

    def region_from_ids(
        self,
        first_id: int,
        last_id: int,
        *,
        confidence: float = 0.8,
        reason: str = "Detected ad",
        transcript_excerpt: str = "",
    ) -> tuple[AdRegion, list[str]]:
        """Map inclusive line IDs to an :class:`AdRegion`."""
        first, last, flags = self.resolve_ids(first_id, last_id)
        start_seg = self.segments[first - 1]
        end_seg = self.segments[last - 1]
        start = word_bounded_start(start_seg)
        end = word_bounded_end(end_seg)
        if not transcript_excerpt:
            transcript_excerpt = start_seg.text.strip()[:80]
        region = AdRegion(
            start=start,
            end=end,
            confidence=confidence,
            reason=reason,
            transcript_excerpt=transcript_excerpt,
            first_id=first,
            last_id=last,
        )
        return region, flags

    def proposed_payload(self, regions: list[AdRegion]) -> list[dict]:
        """JSON for the verify pass: IDs plus the mapped clock times."""
        payload: list[dict] = []
        for region in regions:
            item = {
                "first_id": region.first_id,
                "last_id": region.last_id,
                "confidence": region.confidence,
                "reason": region.reason,
                "transcript_excerpt": region.transcript_excerpt,
                "start_clock": fmt_clock(region.start),
                "end_clock": fmt_clock(region.end),
            }
            payload.append(item)
        return payload


def segments_in_window(
    segments: list[TranscriptSegment],
    start: float,
    end: float,
) -> list[TranscriptSegment]:
    """Return segments whose span intersects ``[start, end)``."""
    return [s for s in segments if s.end > start and s.start < end]



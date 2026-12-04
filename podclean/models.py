"""Data models for PodClean pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    """A single word with its timestamp boundaries."""

    text: str
    start: float  # seconds
    end: float  # seconds
    probability: float = 1.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "probability": self.probability,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Word:
        return cls(
            text=data["text"],
            start=float(data["start"]),
            end=float(data["end"]),
            probability=float(data.get("probability", 1.0)),
        )

    def __repr__(self) -> str:
        return f"Word({self.text!r}, {self.start:.2f}s–{self.end:.2f}s)"


@dataclass
class TranscriptSegment:
    """A segment of transcribed audio with word-level detail."""

    start: float  # seconds
    end: float  # seconds
    text: str
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict) -> TranscriptSegment:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=data["text"],
            words=[Word.from_dict(w) for w in data.get("words", [])],
        )

    @property
    def duration(self) -> float:
        return self.end - self.start

    def __repr__(self) -> str:
        preview = self.text[:60] + "..." if len(self.text) > 60 else self.text
        return f"Segment({self.start:.1f}s–{self.end:.1f}s, {preview!r})"


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass
class AdRegion:
    """A detected advertisement region in the audio."""

    start: float  # seconds
    end: float  # seconds
    confidence: float  # 0.0–1.0
    reason: str  # e.g. "Sponsor read for BetterHelp"
    transcript_excerpt: str = ""
    first_id: int | None = None  # inclusive transcript line ID
    last_id: int | None = None  # inclusive transcript line ID
    first_word_id: int | None = None
    last_word_id: int | None = None
    # Legal silence-snap interval for each edge. None means "use ±window".
    start_snap_lo: float | None = None
    start_snap_hi: float | None = None
    end_snap_lo: float | None = None
    end_snap_hi: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, other: AdRegion) -> bool:
        """Check if this region overlaps with another."""
        return self.start < other.end and other.start < self.end

    def merge(self, other: AdRegion) -> AdRegion:
        """Merge two overlapping regions into one."""
        earlier = self if self.start <= other.start else other
        ending = self if self.end >= other.end else other
        first_ids = [i for i in (self.first_id, other.first_id) if i is not None]
        last_ids = [i for i in (self.last_id, other.last_id) if i is not None]
        return AdRegion(
            start=min(self.start, other.start),
            end=max(self.end, other.end),
            confidence=max(self.confidence, other.confidence),
            reason=f"{self.reason}; {other.reason}",
            transcript_excerpt=self.transcript_excerpt or other.transcript_excerpt,
            first_id=min(first_ids) if first_ids else None,
            last_id=max(last_ids) if last_ids else None,
            first_word_id=earlier.first_word_id,
            last_word_id=ending.last_word_id,
            start_snap_lo=earlier.start_snap_lo,
            start_snap_hi=earlier.start_snap_hi,
            end_snap_lo=ending.end_snap_lo,
            end_snap_hi=ending.end_snap_hi,
        )

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "reason": self.reason,
            "transcript_excerpt": self.transcript_excerpt,
            "first_id": self.first_id,
            "last_id": self.last_id,
            "first_word_id": self.first_word_id,
            "last_word_id": self.last_word_id,
            "start_snap_lo": self.start_snap_lo,
            "start_snap_hi": self.start_snap_hi,
            "end_snap_lo": self.end_snap_lo,
            "end_snap_hi": self.end_snap_hi,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AdRegion:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            confidence=float(data.get("confidence", 0.8)),
            reason=str(data.get("reason", "Detected ad")),
            transcript_excerpt=str(data.get("transcript_excerpt", "")),
            first_id=data.get("first_id"),
            last_id=data.get("last_id"),
            first_word_id=data.get("first_word_id"),
            last_word_id=data.get("last_word_id"),
            start_snap_lo=_optional_float(data.get("start_snap_lo")),
            start_snap_hi=_optional_float(data.get("start_snap_hi")),
            end_snap_lo=_optional_float(data.get("end_snap_lo")),
            end_snap_hi=_optional_float(data.get("end_snap_hi")),
        )

    def __repr__(self) -> str:
        ids = ""
        if self.first_id is not None and self.last_id is not None:
            ids = f", #{self.first_id}–#{self.last_id}"
        return (
            f"Ad({self.start:.1f}s–{self.end:.1f}s, "
            f"{self.duration:.0f}s, {self.confidence:.0%}{ids}, {self.reason!r})"
        )


@dataclass
class EpisodeInfo:
    """Metadata about a podcast episode."""

    title: str
    published: str = ""
    duration: str = ""
    audio_url: str = ""
    description: str = ""

    def __repr__(self) -> str:
        return f"Episode({self.title!r}, {self.published})"


@dataclass
class ProcessingResult:
    """Result of processing a podcast episode."""

    original_duration: float  # seconds
    cleaned_duration: float  # seconds
    ads_removed: int
    ad_regions: list[AdRegion]
    output_path: str
    transcript_segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def time_saved(self) -> float:
        return self.original_duration - self.cleaned_duration

    @property
    def time_saved_pct(self) -> float:
        if self.original_duration == 0:
            return 0.0
        return (self.time_saved / self.original_duration) * 100

    def summary(self) -> str:
        """Human-readable summary of processing results."""

        def fmt_time(seconds: float) -> str:
            m, s = divmod(int(seconds), 60)
            h, m = divmod(m, 60)
            if h > 0:
                return f"{h}h {m:02d}m {s:02d}s"
            return f"{m}m {s:02d}s"

        lines = [
            f"Original duration:  {fmt_time(self.original_duration)}",
            f"Cleaned duration:   {fmt_time(self.cleaned_duration)}",
            f"Time saved:         {fmt_time(self.time_saved)} ({self.time_saved_pct:.1f}%)",
            f"Ads removed:        {self.ads_removed}",
            f"Output:             {self.output_path}",
        ]
        return "\n".join(lines)

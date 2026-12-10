"""Word-index edge refinement and silence snapping.

The line-level detector picks ``first_id`` / ``last_id``. A second call
picks the first and last *ad* words inside those lines (plus a little
neighboring context). Cuts then move to a nearby low-energy gap, without
entering a neighboring non-ad word or landing inside a word.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from podclean.models import AdRegion, TranscriptSegment, Word
from podclean.regions import RegionDecision
from podclean.timing import fmt_clock

DEFAULT_CONTEXT_WORDS = 6
DEFAULT_SNAP_WINDOW_SECONDS = 1.0
DEFAULT_SILENCE_DBFS = -40.0
_FRAME_MS = 20


@dataclass(frozen=True)
class IndexedWord:
    """One Whisper word with a stable 1-based id."""

    word_id: int
    line_id: int
    word: Word


class WordIndex:
    """Flat word list for an episode. IDs match the order Whisper returned."""

    def __init__(self, segments: list[TranscriptSegment]) -> None:
        self.words: list[IndexedWord] = []
        for line_index, segment in enumerate(segments):
            line_id = line_index + 1
            for word in segment.words:
                if not _finite(word.start) or not _finite(word.end):
                    continue
                if word.end <= word.start:
                    continue
                self.words.append(
                    IndexedWord(
                        word_id=len(self.words) + 1,
                        line_id=line_id,
                        word=word,
                    )
                )
        self.by_id = {item.word_id: item for item in self.words}

    def window_for_lines(
        self,
        first_id: int | None,
        last_id: int | None,
        *,
        context_words: int = DEFAULT_CONTEXT_WORDS,
    ) -> list[IndexedWord]:
        """Words on the chosen lines, plus a few words on either side."""
        if first_id is None or last_id is None or not self.words:
            return []
        first = min(first_id, last_id)
        last = max(first_id, last_id)
        inside = [w for w in self.words if first <= w.line_id <= last]
        if not inside:
            return []
        start_at = max(0, self.words.index(inside[0]) - context_words)
        end_at = min(len(self.words), self.words.index(inside[-1]) + 1 + context_words)
        return self.words[start_at:end_at]

    def previous(self, item: IndexedWord) -> IndexedWord | None:
        pos = self.words.index(item)
        if pos == 0:
            return None
        return self.words[pos - 1]

    def next(self, item: IndexedWord) -> IndexedWord | None:
        pos = self.words.index(item)
        if pos + 1 >= len(self.words):
            return None
        return self.words[pos + 1]


def format_word_window(window: list[IndexedWord]) -> str:
    """Render words as ``[wID line N MM:SS.t–MM:SS.t] text``."""
    lines = []
    for item in window:
        lines.append(
            f"[w{item.word_id} line {item.line_id} "
            f"{fmt_clock(item.word.start)}–{fmt_clock(item.word.end)}] "
            f"{item.word.text}"
        )
    return "\n".join(lines)


EDGE_PROMPT = """\
You are tightening the edges of one podcast ad that was already localized
to transcript lines. You do not pick times. You pick word IDs from the list.

Each word is shown as `[wID line N MM:SS.t–MM:SS.t] text`.
The list is the chosen lines plus a few neighboring words.

Return JSON only:
{"first_word_id": <int>, "last_word_id": <int>}

Rules:
- first_word_id is the first word that is part of the ad.
- last_word_id is the last word that is part of the ad.
- Both IDs must appear in the list. first_word_id must not come after last_word_id.
- If the last ad line continues into the show, stop at the last ad word.
  Do not include the show's first words (for example a host welcome after the sponsor).
- If the first ad line begins with the end of the show, start at the first ad word.
- Do not emit seconds.
"""


EDGE_BATCH_PROMPT = """\
You are tightening the edges of several podcast ads that were already
localized to transcript lines. You do not pick times. For each region you
pick word IDs from that region's own list.

Each region below is introduced by `=== REGION N ===` and lists its words as
`[wID line L MM:SS.t–MM:SS.t] text`. Each list is the chosen lines plus a
few neighboring words. Word IDs are unique across the whole episode, but
neighboring regions can share context words, so only use IDs that appear in
the list under the region you are answering.

Return JSON only, with exactly one entry per region:
{"edges": [{"region": <N>, "first_word_id": <int>, "last_word_id": <int>}, ...]}

Rules, applied to each region independently:
- first_word_id is the first word that is part of that region's ad.
- last_word_id is the last word that is part of that region's ad.
- Both IDs must appear in that same region's list. first_word_id must not
  come after last_word_id.
- If the last ad line continues into the show, stop at the last ad word.
  Do not include the show's first words (for example a host welcome after the sponsor).
- If the first ad line begins with the end of the show, start at the first ad word.
- Never use a word ID from a different region.
- Do not emit seconds.
"""


def format_edge_batch(
    windows: list[tuple[int, list[IndexedWord]]],
) -> str:
    """Render ``(region_number, window)`` pairs for the batched edge prompt."""
    blocks = []
    for number, window in windows:
        blocks.append(f"=== REGION {number} ===\n{format_word_window(window)}")
    return "\n\n".join(blocks)


def apply_batch_word_refinement(
    raw_text: str,
    regions: list[AdRegion],
    windows: list[list[IndexedWord]],
    index: WordIndex,
    *,
    snap_window: float = DEFAULT_SNAP_WINDOW_SECONDS,
) -> list[tuple[AdRegion, RegionDecision]]:
    """Map one batched reply onto every region.

    ``windows[i]`` is the word list shown for ``regions[i]`` (region number
    ``i + 1`` in the prompt). Each region is validated against its own window
    only, so a bad or missing entry keeps just that region's line bounds
    while the others still get word edges. An unparseable reply keeps line
    bounds everywhere.
    """
    payload = _load_object(raw_text)
    entries: dict[int, dict] = {}
    if payload is not None:
        raw_edges = payload.get("edges")
        if isinstance(raw_edges, list):
            for position, item in enumerate(raw_edges, 1):
                if not isinstance(item, dict):
                    continue
                number = _as_int(item.get("region"))
                if number is None:
                    # Tolerate a reply that omits region numbers but keeps order.
                    number = position if len(raw_edges) == len(regions) else None
                if number is not None and number not in entries:
                    entries[number] = item

    results: list[tuple[AdRegion, RegionDecision]] = []
    for number, (region, window) in enumerate(zip(regions, windows), 1):
        if payload is None:
            results.append(
                _fallback(
                    region,
                    index,
                    snap_window,
                    "word refinement JSON could not be parsed",
                )
            )
            continue
        entry = entries.get(number)
        if entry is None:
            results.append(
                _fallback(
                    region,
                    index,
                    snap_window,
                    f"batched word refinement had no entry for region {number}",
                )
            )
            continue
        results.append(
            apply_word_refinement(
                entry, region, window, index, snap_window=snap_window
            )
        )
    return results


def apply_word_refinement(
    raw_text: str | dict,
    region: AdRegion,
    window: list[IndexedWord],
    index: WordIndex,
    *,
    snap_window: float = DEFAULT_SNAP_WINDOW_SECONDS,
) -> tuple[AdRegion, RegionDecision]:
    """Map a word-id reply onto *region*. Invalid replies keep line bounds.

    *raw_text* may also be an already-parsed ``{"first_word_id", "last_word_id"}``
    object, which the batched path uses.
    """
    allowed = {item.word_id: item for item in window}
    payload = raw_text if isinstance(raw_text, dict) else _load_object(raw_text)
    if payload is None:
        return _fallback(region, index, snap_window, "word refinement JSON could not be parsed")

    first = _as_int(payload.get("first_word_id"))
    last = _as_int(payload.get("last_word_id"))
    if first is None or last is None:
        return _fallback(region, index, snap_window, "word refinement missing word ids")
    if first not in allowed or last not in allowed:
        return _fallback(
            region,
            index,
            snap_window,
            f"word ids {first}–{last} are outside the shown window",
        )
    first_word = allowed[first]
    last_word = allowed[last]
    if first_word.word.start > last_word.word.start:
        return _fallback(
            region,
            index,
            snap_window,
            "first_word_id is after last_word_id",
        )
    if last_word.word.end <= first_word.word.start:
        return _fallback(region, index, snap_window, "word span is empty")

    updated = _with_words(
        region,
        index,
        first_word,
        last_word,
        snap_window,
    )
    return updated, RegionDecision(
        action="repair",
        reason="edges set to first and last ad words",
        stage="word-edge",
        original=region.to_dict(),
        region=updated,
        flags=["word_edge"],
    )


def snap_regions(
    audio,
    regions: list[AdRegion],
    *,
    radius_s: float = DEFAULT_SNAP_WINDOW_SECONDS,
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
) -> list[AdRegion]:
    """Move each edge to the nearest quiet gap inside its legal window."""
    snapped: list[AdRegion] = []
    for region in regions:
        start = snap_time(
            audio,
            region.start,
            _bound(region.start_snap_lo, region.start - radius_s),
            _bound(region.start_snap_hi, region.start + radius_s),
            radius_s=radius_s,
            silence_dbfs=silence_dbfs,
        )
        end = snap_time(
            audio,
            region.end,
            _bound(region.end_snap_lo, region.end - radius_s),
            _bound(region.end_snap_hi, region.end + radius_s),
            radius_s=radius_s,
            silence_dbfs=silence_dbfs,
        )
        if end <= start:
            snapped.append(region)
            continue
        snapped.append(
            AdRegion(
                start=start,
                end=end,
                confidence=region.confidence,
                reason=region.reason,
                transcript_excerpt=region.transcript_excerpt,
                first_id=region.first_id,
                last_id=region.last_id,
                first_word_id=region.first_word_id,
                last_word_id=region.last_word_id,
                start_snap_lo=region.start_snap_lo,
                start_snap_hi=region.start_snap_hi,
                end_snap_lo=region.end_snap_lo,
                end_snap_hi=region.end_snap_hi,
            )
        )
    return snapped


def snap_time(
    audio,
    edge_s: float,
    hard_lo: float,
    hard_hi: float,
    *,
    radius_s: float = DEFAULT_SNAP_WINDOW_SECONDS,
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
) -> float:
    """Return a cut time near *edge_s* that sits in a low-energy gap.

    The search is the intersection of ``[edge ± radius]`` and
    ``[hard_lo, hard_hi]``. ``hard_lo`` / ``hard_hi`` are word boundaries:
    the start cut may not enter the previous non-ad word or the first ad
    word, and the end cut may not enter the last ad word or the next
    non-ad word. If no quiet frame exists, the edge stays put unless it
    lies outside the legal interval, in which case it is pulled to the
    nearest legal endpoint still inside the radius.
    """
    if hard_hi < hard_lo:
        # Overlapping word timestamps leave no legal gap. Swapping the
        # bounds would search inside a word.
        return edge_s
    lo = max(hard_lo, edge_s - radius_s)
    hi = min(hard_hi, edge_s + radius_s)
    duration_s = len(audio) / 1000.0
    lo = max(0.0, lo)
    hi = min(duration_s, hi)
    if hi - lo < 0.01:
        return _clamp_edge(edge_s, hard_lo, hard_hi, radius_s)

    best_t: float | None = None
    best_dist: float | None = None
    frame_s = _FRAME_MS / 1000.0
    t = lo
    while t + frame_s <= hi + 1e-6:
        start_ms = int(round(t * 1000))
        end_ms = min(len(audio), start_ms + _FRAME_MS)
        if end_ms <= start_ms:
            break
        chunk = audio[start_ms:end_ms]
        level = _dbfs(chunk)
        if level <= silence_dbfs:
            center = (start_ms + end_ms) / 2000.0
            dist = abs(center - edge_s)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_t = center
        t += frame_s
    if best_t is not None:
        return best_t
    return _clamp_edge(edge_s, lo, hi, radius_s)


def _clamp_edge(edge_s: float, lo: float, hi: float, radius_s: float) -> float:
    if lo <= edge_s <= hi:
        return edge_s
    target = lo if edge_s < lo else hi
    if abs(target - edge_s) <= radius_s + 1e-6:
        return target
    return edge_s


def _with_words(
    region: AdRegion,
    index: WordIndex,
    first_word: IndexedWord,
    last_word: IndexedWord,
    snap_window: float,
) -> AdRegion:
    prev = index.previous(first_word)
    nxt = index.next(last_word)
    start_lo = prev.word.end if prev is not None else first_word.word.start - snap_window
    end_hi = nxt.word.start if nxt is not None else last_word.word.end + snap_window
    return AdRegion(
        start=first_word.word.start,
        end=last_word.word.end,
        confidence=region.confidence,
        reason=region.reason,
        transcript_excerpt=region.transcript_excerpt,
        first_id=region.first_id,
        last_id=region.last_id,
        first_word_id=first_word.word_id,
        last_word_id=last_word.word_id,
        start_snap_lo=start_lo,
        start_snap_hi=first_word.word.start,
        end_snap_lo=last_word.word.end,
        end_snap_hi=end_hi,
    )


def _fallback(
    region: AdRegion,
    index: WordIndex,
    snap_window: float,
    reason: str,
) -> tuple[AdRegion, RegionDecision]:
    """Keep the line times. Snap may only move outward, up to the next word."""
    window = index.window_for_lines(region.first_id, region.last_id, context_words=0)
    start_lo = region.start - snap_window
    end_hi = region.end + snap_window
    if window:
        prev = index.previous(window[0])
        nxt = index.next(window[-1])
        if prev is not None:
            start_lo = prev.word.end
        if nxt is not None:
            end_hi = nxt.word.start
    updated = AdRegion(
        start=region.start,
        end=region.end,
        confidence=region.confidence,
        reason=region.reason,
        transcript_excerpt=region.transcript_excerpt,
        first_id=region.first_id,
        last_id=region.last_id,
        start_snap_lo=start_lo,
        start_snap_hi=region.start,
        end_snap_lo=region.end,
        end_snap_hi=end_hi,
    )
    return updated, RegionDecision(
        action="keep",
        reason=reason + "; keeping line bounds",
        stage="word-edge",
        original=region.to_dict(),
        region=updated,
        flags=["word_edge_fallback"],
    )


def _load_object(raw_text: str) -> dict | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    return payload


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def _bound(value: float | None, default: float) -> float:
    return default if value is None else value


def _dbfs(chunk) -> float:
    try:
        level = chunk.dBFS
    except Exception:
        return 0.0
    if level != level:  # NaN
        return 0.0
    return float(level)

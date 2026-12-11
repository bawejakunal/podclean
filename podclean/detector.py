"""LLM-based advertisement detection using Google Gemini.

Sends a numbered, timestamped podcast transcript to the Gemini API and
parses structured JSON (line IDs, not free-form seconds) to identify ad
segments.  One detect call covers the whole episode by default.  Overlapping
windows are a fallback for very long transcripts, then merged.  An optional
verification pass can only accept / reject / adjust by ID, and confidence
filtering is configurable.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from rich.console import Console

from podclean.config import Config, get_config
from podclean.edges import (
    EDGE_BATCH_PROMPT,
    EDGE_PROMPT,
    WordIndex,
    apply_batch_word_refinement,
    apply_word_refinement,
    format_edge_batch,
    format_word_window,
)
from podclean.gemini import (
    DETECTION_RESPONSE_SCHEMA,
    EDGE_BATCH_RESPONSE_SCHEMA,
    EDGE_RESPONSE_SCHEMA,
    VERIFY_RESPONSE_SCHEMA,
    GeminiClient,
    GeminiResult,
)
from podclean.models import AdRegion, TranscriptSegment
from podclean.regions import RegionDecision, merge_regions, sanitize_regions
from podclean.runlog import RunLog
from podclean.timing import fmt_duration
from podclean.transcript import TranscriptIndex, segments_in_window

console = Console()

# Conservative English heuristic for "is this transcript huge?". Numbered
# transcript lines over-count slightly because of clocks and punctuation.
_CHARS_PER_TOKEN = 4


def estimate_prompt_tokens(text: str) -> int:
    """Rough token count from character length (used only for chunk gating)."""
    if not text:
        return 0
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _split_overlapping_windows(
    segments: list[TranscriptSegment],
    total_duration: float,
    *,
    chunk_duration: float,
    chunk_overlap: float,
) -> list[tuple[list[TranscriptSegment], float, float]]:
    """Split *segments* into overlapping time windows.

    Used only after the detect-chunk threshold is exceeded.  A window
    longer than the episode (or an episode that fits in one window)
    returns a single full-span tuple.
    """
    if not segments:
        return []
    if chunk_duration <= 0 or total_duration <= chunk_duration:
        return [(segments, 0.0, total_duration)]

    step = chunk_duration - chunk_overlap
    if step <= 0:
        step = chunk_duration

    chunks: list[tuple[list[TranscriptSegment], float, float]] = []
    chunk_start = 0.0
    while chunk_start < total_duration:
        chunk_end = chunk_start + chunk_duration
        chunk_segments = segments_in_window(segments, chunk_start, chunk_end)
        if chunk_segments:
            chunks.append(
                (chunk_segments, chunk_start, min(chunk_end, total_duration))
            )
        chunk_start += step
    return chunks


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_DETECTION_SYSTEM_PROMPT = """\
You are an expert podcast ad detector. Analyze a timestamped transcript and
identify every advertisement, sponsorship, or promotional segment.

This input is often a **complete episode**, not a short excerpt. Walk the
transcript from the first line to the last and return **every distinct ad
break** you find: pre-roll, every mid-roll (episodes commonly have several),
and post-roll. Do not stop after the first ad. Do not skip later breaks
because you already emitted one. Separate breaks are separate regions —
do not merge ads that have minutes of real show content between them. If
this input is only a window of a longer episode, still return every ad
inside THIS window.

A product or service ad read is a **contiguous commercial pitch**, usually
30–180 seconds (often 60–120 for host-reads). It is not a single brand-name
utterance. Conversational and interview-style shows in particular run long
host-reads rather than short drop-ins; mark the entire pitch.

Typical host-read structure:
1. **Transition / bookend in** — "we'll be right back", "quick break",
   "thanks to our partners", "this episode is brought to you by…",
   "support for the show comes from…", "before we continue…",
   "and now a word from…".
2. **Sponsor intro** — brand name plus category (mattress, CRM, AI tool,
   vacuum, electrolyte drink, clothing, therapy app, etc.).
3. **Problem framing** — "if you're tired of…", "most teams struggle with…",
   "I used to waste hours on…".
4. **Product pitch** — features, benefits, who it is for, how the host uses
   it, social proof.
5. **Offer / CTA** — discount, free trial, "go to …", "visit … slash …",
   spelled-out URLs ("<brand> dot com slash <show>"), promo codes
   ("use code <SHOW>"), "link in the show notes".
6. **Transition / bookend out** — "okay, back to the conversation",
   "now back to my chat with…", "thanks again to …", "let's get back to it".

Mark from the first transition or sponsor intro through the CTA and the
return-to-show line. Include bookend transitions. Prefer slightly wider
boundaries over cutting mid-sentence into real interview content.

Each transcript line looks like `[#ID MM:SS.t–MM:SS.t] spoken words…`.
The ID is the only handle you use to mark a region. An ad is a **run of
consecutive IDs** that stay in commercial register, not the one line
where the brand first appears. Example shape (illustrative):

```
[#40 12:04.0–12:07.8] we'll take a quick break and be right back
[#41 12:08.0–12:11.4] this episode is brought to you by Acme Widgets
[#42 12:12.0–12:19.5] if you've been looking for a simpler way to keep your home clean
[#43 12:20.0–12:34.2] Acme's new robot vacuum maps your floor and empties itself
[#44 12:35.0–12:47.1] I've been using it for months and it's honestly been a game changer
[#45 12:48.0–12:54.6] listeners get twenty percent off at acme dot com slash podcast
[#46 12:55.0–13:01.3] use code PODCAST for that deal
[#47 13:02.0–13:07.5] okay, thanks Acme — now back to my conversation with my guest
[#48 13:08.0–13:14.0] so you were saying about decision making…
```

Correct region: first_id=40, last_id=47 — the whole break, including the
return-to-show line. The last ad line is #47; do **not** stop at #46.
Wrong: first_id=41, last_id=41 because "Acme" appeared once.
Wrong: emitting start/end seconds, minute numbers, or clock labels.

Multiple sponsors back-to-back in one break: emit **one region per sponsor
block**, or one merged region covering the whole break if they share the
same bookends. Each region must last the full pitch. Never return a
1–2 line stub whose `reason` lists every brand.

Placement (list each one; a full episode usually has more than one):
- Pre-roll: often right after the cold open / theme, before the interview.
- Mid-roll: inserted mid-episode with bookend transitions. There are often
  several distinct mid-rolls — emit each break, not only the first.
- Post-roll: after wrap-up, before credits.

Categories to detect:
1. **Host-read sponsor messages** — full product/service pitches.
2. **Pre-roll / post-roll ads**.
3. **Mid-roll ad breaks**.
4. **Self-promotion** — newsletter sign-ups, membership or subscription
   platforms, merch store, the host's book/course/tour, "my new book",
   event ticket links. Include the full plug, not just the title
   mentioned inside interview discussion. Watch for the show's own store
   or website ("<show> dot com slash store") and branded physical
   merchandise.
5. **Transition phrases** that bookend ads — include them in the region.

Lexical / transcript cues (Whisper output is messy — still count these):
- Sponsor framing: brought to you by, sponsored by, partner, today's
  sponsor, thanks to, support comes from, ad break, commercial break.
- CTA / offer: promo code, discount code, use code, percent off, free
  trial, free month, limited time, exclusive offer for listeners.
- URL / destination: go to, visit, head to, check out, dot com,
  slash [show name], .com/, http-ish phrases, "link in the
  description/show notes".
- Brand + category in commercial tone (not a casual namedrop): mattress,
  vacuum, avatar, CRM, VPN, credit card, meal kit, skincare, etc. paired
  with pitch language.

What is NOT an ad:
- Guest mentioning a company as part of the interview ("when I was at
  my last company…", "we built that on top of their API").
- Host naming a product once without pitch or CTA.
- Brief thanks without a commercial block.
- Discussion of advertising or business models as an interview topic.

Boundaries:
- Use only the `#ID` values printed on each line. Never convert clocks
  to seconds and never invent timestamps.
- `first_id` is the first commercial-register line (often a bookend in).
- `last_id` is the last commercial-register line (often a bookend out).
  Because each line already lists its end time, picking the last ad line
  includes that line's full duration — do not subtract a line to "stop
  before" the CTA.
- IDs are inclusive. first_id <= last_id. Both must appear in THIS
  transcript excerpt.
- Host-read product/service ads are almost never 1–5 seconds / 1–2 lines.
  If you name a sponsor and confidence is high, the region should usually
  cover **at least ~20–30s** and typically **45–120s+** unless the
  transcript clearly ends the pitch sooner.
- Do not collapse four sponsors into a 2-line span with a combined
  reason — split or expand to the true boundaries.
- Include bookend transitions in the region.
- Prefer slightly wider boundaries over cutting into real content.

Output:
- Return a JSON object `{"ads": [...]}` containing **all** ad breaks in
  this transcript, in chronological order. No commentary before or after.
- Each element of `ads` must have:
    "first_id"           – integer, first transcript line of the ad
    "last_id"            – integer, last transcript line of the ad
    "confidence"         – float 0.0–1.0
    "reason"             – string, short description (e.g. "Host-read sponsor block for <brand>")
    "transcript_excerpt" – string, a short verbatim excerpt (≤80 chars)
- If there are NO ads, return {"ads": []}.
"""

_VERIFICATION_SYSTEM_PROMPT = """\
You are reviewing ad detections made by another system on a podcast
transcript. Proposed detections name transcript line IDs (`first_id` /
`last_id`). Each transcript line looks like
`[#ID MM:SS.t–MM:SS.t] spoken words…`.

You may ONLY accept, reject, or adjust by ID. Never emit start/end
seconds or clock labels as boundaries. Code maps IDs to times.

Goals:
1. Confirm or reject each proposed ad region.
2. **Expand stub regions** that clearly name a sponsor but are far too
   short (about 1–5s, or well under ~20–30s). Grow them to the full
   contiguous pitch: bookend in → intro → problem → features → CTA →
   bookend out. Typical host-reads are 45–120s+ (often 60–120). Expand
   by changing IDs (`action` = "adjust") — not by inventing times.
3. **Recover missed full reads**, especially long conversational host-reads
   that read as a sustained commercial block rather than a short cue
   phrase. Put recovered regions in `missed` with first_id/last_id.
4. **Reject collapsing multiple distinct mid-rolls into one tiny window.**
   If several brands are jammed into a short time span (or a combined
   `reason` lists several different sponsors), split them into
   full-length regions — or one merged region covering the whole break if
   they share the same bookends. Never keep a 2-line stub.
5. Adjust start/end IDs if they are slightly off. Include bookend
   transitions. Prefer slightly wider boundaries over cutting mid-sentence.

A 2-line region whose reason lists several sponsors is almost always
wrong. Look at the surrounding `#ID` lines and keep commercial-register
lines.

What is NOT an ad: interview namedrops ("when I was at my last
company…"), a one-off product mention without pitch/CTA, brief thanks
without a commercial block, or discussion of advertising as a topic.

For each proposed region, emit one review:
    "first_id", "last_id"  – the IDs of the proposal you are reviewing
    "action"               – "accept" | "reject" | "adjust"
    "new_first_id"         – required when action is "adjust"
    "new_last_id"          – required when action is "adjust"
    "confidence", "reason"

If you disagree with a proposal and cannot pick valid IDs, reject it
rather than guessing. If a proposal is already a full-length, correctly
ID'd region, accept it unchanged.

Return a JSON object:
    {"reviews": [...], "missed": [...]}

`missed` may be an empty array. Return ONLY the JSON object.
"""


class AdDetector:
    """Detects advertisement segments in a podcast transcript via Gemini."""

    def __init__(
        self,
        *,
        config: Config | None = None,
        client: GeminiClient | None = None,
        run_log: RunLog | None = None,
    ) -> None:
        self._cfg = config or get_config()
        if client is not None:
            self._client = client
        else:
            if not self._cfg.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set.  "
                    "Get a free key at https://aistudio.google.com/apikey"
                )
            self._client = GeminiClient(
                self._cfg.gemini_api_key,
                model=self._cfg.llm_model,
                fallback_model=self._cfg.llm_fallback_model,
                temperature=self._cfg.llm_temperature,
                thinking_level=self._cfg.llm_thinking_level,
                retry_waits=self._cfg.llm_retry_waits,
                timeout_seconds=self._cfg.llm_timeout_seconds,
                run_log=run_log,
            )
        self._run_log = run_log
        # Logical Gemini calls this detector made, by call name (detect,
        # verify, edges, ...). Retries are counted separately by the client.
        self._call_counts: dict[str, int] = {}
        self._confidence_threshold = self._cfg.detection_confidence_threshold
        self._chunk_threshold_seconds = (
            self._cfg.detect_chunk_threshold_minutes * 60
        )
        self._chunk_threshold_tokens = self._cfg.detect_chunk_threshold_tokens
        self._chunk_duration = self._cfg.chunk_duration_minutes * 60
        self._chunk_overlap = self._cfg.chunk_overlap_minutes * 60
        self._verification_pass = self._cfg.verification_pass
        self._buffer_seconds = self._cfg.buffer_seconds
        self._min_ad_seconds = self._cfg.min_ad_seconds
        self._max_ad_seconds = self._cfg.max_ad_seconds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_ads(
        self, segments: list[TranscriptSegment]
    ) -> list[AdRegion]:
        """Detect ads in *segments* and return a sorted list of ad regions.

        Pipeline:
        1. Number every transcript line with an ID and start+end times.
        2. Send the full transcript in one detect call, unless duration or
           a token estimate exceeds the chunk threshold; then split into
           overlapping windows.
        3. Parse first_id/last_id from each detect response.
        4. Map IDs back to word-bounded times; drop invalid mappings.
        5. Merge overlapping detections across windows when chunking ran.
        6. (Optional) Verify: accept / reject / adjust by ID only.
        7. Apply confidence-threshold filter and length bounds.
        8. Refine each edge to the first and last ad word.
        9. Add buffer padding (default 0) for any extra margin.
        """
        if not segments:
            return []

        index = TranscriptIndex(segments)
        total_duration = segments[-1].end
        console.print(
            f"[bold blue]Ad Detection[/] – analysing "
            f"{fmt_duration(total_duration)} of transcript "
            f"({len(segments)} segments)  "
            f"model=[cyan]{self._cfg.llm_model}[/]"
        )
        if self._run_log is not None:
            self._run_log.update_meta(
                llm_model=self._cfg.llm_model,
                llm_fallback_model=self._cfg.llm_fallback_model,
                llm_thinking_level=self._cfg.llm_thinking_level,
                llm_temperature=self._cfg.llm_temperature,
                segment_count=len(segments),
                transcript_duration=total_duration,
            )

        chunks = self._build_chunks(index)
        full_episode = len(chunks) == 1
        if full_episode:
            console.print(
                "  Sending the full transcript in [cyan]1[/] detect call"
            )
        else:
            console.print(
                "  Episode exceeds chunk threshold "
                f"({self._cfg.detect_chunk_threshold_minutes:g} min / "
                f"{self._cfg.detect_chunk_threshold_tokens} tokens); "
                f"split into [cyan]{len(chunks)}[/] overlapping window(s)"
            )
        if self._run_log is not None:
            self._run_log.update_meta(
                detect_calls=len(chunks),
                detect_chunked=not full_episode,
                detect_chunk_threshold_minutes=(
                    self._cfg.detect_chunk_threshold_minutes
                ),
                detect_chunk_threshold_tokens=self._chunk_threshold_tokens,
            )

        all_regions: list[AdRegion] = []
        for idx, (chunk_segments, chunk_start, chunk_end) in enumerate(chunks, 1):
            label = (
                "Detect"
                if full_episode
                else f"Chunk {idx}/{len(chunks)}"
            )
            with console.status(f"  [yellow]{label}[/] – querying Gemini…"):
                regions = self._detect_chunk(
                    index,
                    chunk_segments,
                    idx,
                    chunk_start,
                    chunk_end,
                    full_episode=full_episode,
                )
            found = "Detect" if full_episode else f"Chunk {idx}"
            console.print(
                f"  {found}: found [magenta]{len(regions)}[/] candidate region(s)"
            )
            all_regions.extend(regions)

        if self._run_log is not None:
            self._run_log.save_stage("chunk-candidates", all_regions)

        # Validity (no length bounds yet — verify may expand stubs)
        valid, decisions = sanitize_regions(
            all_regions,
            total_duration,
            stage="detect",
            min_seconds=None,
            max_seconds=None,
        )
        self._record_decisions(decisions)

        merged = merge_regions(valid)
        console.print(
            f"  Merged to [cyan]{len(merged)}[/] distinct region(s)"
        )
        if self._run_log is not None:
            self._run_log.save_stage("merged", merged)

        if self._verification_pass and merged:
            with console.status("  [yellow]Running verification pass…[/]"):
                merged = self._verify(index, merged, total_duration)
            console.print(
                f"  Verified: [cyan]{len(merged)}[/] region(s) confirmed"
            )
            if self._run_log is not None:
                self._run_log.save_stage("verified", merged)

        filtered = [
            r for r in merged if r.confidence >= self._confidence_threshold
        ]
        dropped_conf = len(merged) - len(filtered)
        if dropped_conf:
            console.print(
                f"  Filtered out [dim]{dropped_conf}[/] "
                f"low-confidence region(s) "
                f"(threshold={self._confidence_threshold:.0%})"
            )
            self._record_decisions(
                [
                    RegionDecision(
                        action="drop",
                        reason=f"confidence {r.confidence:.2f} < "
                        f"{self._confidence_threshold:.2f}",
                        stage="confidence",
                        original=r.to_dict(),
                        flags=["low_confidence"],
                    )
                    for r in merged
                    if r.confidence < self._confidence_threshold
                ]
            )
        if self._run_log is not None:
            self._run_log.save_stage("filtered", filtered)

        bounded, length_decisions = sanitize_regions(
            filtered,
            total_duration,
            stage="length",
            min_seconds=self._min_ad_seconds,
            max_seconds=self._max_ad_seconds,
        )
        self._record_decisions(length_decisions)

        refined = self._refine_word_edges(index, bounded)
        if self._run_log is not None:
            self._run_log.save_stage("word-edges", refined)

        padded = self._apply_buffer(refined, total_duration)
        padded, pad_decisions = sanitize_regions(
            padded,
            total_duration,
            stage="buffer",
            min_seconds=None,
            max_seconds=None,
        )
        self._record_decisions(pad_decisions)
        if self._run_log is not None:
            self._run_log.save_stage("final", padded)

        console.print(
            f"[bold green]✓[/] Detected [bold]{len(padded)}[/] ad region(s) "
            f"totalling [bold]{fmt_duration(sum(r.duration for r in padded))}[/]"
        )
        self._log_call_summary()
        return padded

    def gemini_call_summary(self) -> dict:
        """Gemini usage so far for this episode.

        ``calls`` are logical calls (detect, verify, edges). ``requests`` also
        counts retries and fallback attempts when the client reports them;
        that is the figure that uses up the daily quota.
        """
        calls = sum(self._call_counts.values())
        summary: dict = {"calls": calls, "by_call": dict(self._call_counts)}
        stats_fn = getattr(self._client, "usage_stats", None)
        if callable(stats_fn):
            stats = stats_fn()
            summary["requests"] = stats.get("requests", calls)
            summary["failed_requests"] = stats.get("failed_requests", 0)
            summary["fallback_requests"] = stats.get("fallback_requests", 0)
        else:
            summary["requests"] = calls
        return summary

    def _log_call_summary(self) -> None:
        summary = self.gemini_call_summary()
        parts = ", ".join(
            f"{name} {count}" for name, count in summary["by_call"].items()
        )
        extra = ""
        retries = summary["requests"] - summary["calls"]
        if retries > 0:
            extra = (
                f"; {summary['requests']} API requests including "
                f"{retries} retry/fallback"
            )
        console.print(
            f"  Gemini calls this episode: [bold cyan]{summary['calls']}[/]"
            + (f" ({parts})" if parts else "")
            + extra
        )
        if self._run_log is not None:
            self._run_log.update_meta(
                gemini_calls=summary["calls"],
                gemini_requests=summary["requests"],
                gemini_calls_by_name=summary["by_call"],
            )

    # ------------------------------------------------------------------
    # Transcript formatting (ID protocol)
    # ------------------------------------------------------------------

    @staticmethod
    def _format_transcript(segments: list[TranscriptSegment]) -> str:
        """Render segments as ``[#ID MM:SS.t–MM:SS.t] text`` lines.

        Kept as a convenience for tests; production formatting goes through
        :class:`TranscriptIndex` so IDs stay global across chunks.
        """
        return TranscriptIndex(segments).format()

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def _exceeds_chunk_threshold(
        self, index: TranscriptIndex, total_duration: float
    ) -> bool:
        """True when the episode is long enough to split into windows."""
        if total_duration > self._chunk_threshold_seconds:
            return True
        if self._chunk_threshold_tokens > 0:
            tokens = estimate_prompt_tokens(index.format())
            if tokens > self._chunk_threshold_tokens:
                return True
        return False

    def _build_chunks(
        self, index: TranscriptIndex
    ) -> list[tuple[list[TranscriptSegment], float, float]]:
        """Return overlapping windows, or one full-episode window.

        Chunking runs only when duration or the token estimate exceeds the
        configured threshold.  Returns ``(chunk_segments, chunk_start, chunk_end)``.
        """
        segments = index.segments
        if not segments:
            return []

        total_duration = segments[-1].end
        if not self._exceeds_chunk_threshold(index, total_duration):
            return [(segments, 0.0, total_duration)]
        return _split_overlapping_windows(
            segments,
            total_duration,
            chunk_duration=self._chunk_duration,
            chunk_overlap=self._chunk_overlap,
        )

    # ------------------------------------------------------------------
    # Gemini interaction
    # ------------------------------------------------------------------

    def _detect_chunk(
        self,
        index: TranscriptIndex,
        chunk_segments: list[TranscriptSegment],
        chunk_idx: int,
        chunk_start: float,
        chunk_end: float,
        *,
        full_episode: bool,
    ) -> list[AdRegion]:
        """Send one detect window to Gemini and parse ID-based regions."""
        transcript_text = index.format(chunk_segments)
        if full_episode:
            frame = (
                "--- FULL EPISODE TRANSCRIPT "
                "(scan every line; list every ad break) ---\n"
                f"{transcript_text}\n--- END ---"
            )
            call_name = "detect"
        else:
            frame = (
                "--- TRANSCRIPT EXCERPT "
                "(global episode IDs; one window of a longer episode) ---\n"
                f"{transcript_text}\n--- END ---"
            )
            call_name = f"chunk-{chunk_idx}"
        prompt = f"{_DETECTION_SYSTEM_PROMPT}\n\n{frame}"
        raw = self._call_gemini(
            prompt,
            schema=DETECTION_RESPONSE_SCHEMA,
            call_name=call_name,
        )
        regions, decisions = parse_detection_payload(
            raw, index, stage=call_name
        )
        self._record_decisions(decisions)
        if self._run_log is not None:
            self._run_log.save_stage(call_name, regions)
            self._run_log.update_meta(
                **{f"{call_name}_window": [chunk_start, chunk_end]}
            )
        return regions

    def _verify(
        self,
        index: TranscriptIndex,
        regions: list[AdRegion],
        duration: float,
    ) -> list[AdRegion]:
        """Ask Gemini to accept / reject / adjust detections by ID only."""
        transcript_text = index.format()
        detections_json = json.dumps(index.proposed_payload(regions), indent=2)
        prompt = (
            f"{_VERIFICATION_SYSTEM_PROMPT}\n\n"
            f"--- TRANSCRIPT ---\n{transcript_text}\n--- END ---\n\n"
            f"--- PROPOSED DETECTIONS ---\n{detections_json}\n--- END ---"
        )
        raw = self._call_gemini(
            prompt,
            schema=VERIFY_RESPONSE_SCHEMA,
            call_name="verify",
        )
        verified, decisions = apply_verification(raw, regions, index)
        self._record_decisions(decisions)
        if verified is None:
            console.print(
                "[yellow]Verification returned nothing usable; "
                "keeping pre-verify regions.[/]"
            )
            return regions
        valid, extra = sanitize_regions(
            verified,
            duration,
            stage="verify-sanitize",
            min_seconds=None,
            max_seconds=None,
        )
        self._record_decisions(extra)
        return merge_regions(valid)

    def _call_gemini(
        self, prompt: str, *, schema: dict, call_name: str
    ) -> str:
        result: GeminiResult = self._client.generate(
            prompt, schema=schema, call_name=call_name
        )
        group = "chunk" if call_name.startswith("chunk-") else (
            "edge" if call_name.startswith("edge-") else call_name
        )
        self._call_counts[group] = self._call_counts.get(group, 0) + 1
        if self._run_log is not None and result.model_version:
            self._run_log.update_meta(
                last_model=result.model,
                last_model_version=result.model_version,
                last_usage=result.usage,
            )
        return result.text or ""

    def _record_decisions(self, decisions: list[RegionDecision]) -> None:
        if self._run_log is not None:
            self._run_log.log_decisions(decisions)

    # ------------------------------------------------------------------
    # Post-processing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_regions(regions: list[AdRegion]) -> list[AdRegion]:
        """Merge overlapping or touching ad regions."""
        return merge_regions(regions)

    def _apply_buffer(
        self, regions: list[AdRegion], episode_duration: float
    ) -> list[AdRegion]:
        """Add a small buffer before and after each region for cleaner cuts.

        Clamps to ``[0, episode_duration]`` so we never exceed the audio
        boundaries.
        """
        buffered: list[AdRegion] = []
        for r in regions:
            buffered.append(
                AdRegion(
                    start=max(0.0, r.start - self._buffer_seconds),
                    end=min(episode_duration, r.end + self._buffer_seconds),
                    confidence=r.confidence,
                    reason=r.reason,
                    transcript_excerpt=r.transcript_excerpt,
                    first_id=r.first_id,
                    last_id=r.last_id,
                    first_word_id=r.first_word_id,
                    last_word_id=r.last_word_id,
                    start_snap_lo=r.start_snap_lo,
                    start_snap_hi=r.start_snap_hi,
                    end_snap_lo=r.end_snap_lo,
                    end_snap_hi=r.end_snap_hi,
                )
            )
        return merge_regions(buffered)

    def _refine_word_edges(
        self, index: TranscriptIndex, regions: list[AdRegion]
    ) -> list[AdRegion]:
        """Ask Gemini for the first and last ad word inside each region.

        One batched call for every region by default. ``EDGE_REFINE_MODE=
        per-region`` keeps the older one-call-per-ad path.
        """
        if self._cfg.edge_refine_mode == "per-region":
            return self._refine_word_edges_per_region(index, regions)
        words = WordIndex(index.segments)
        windows: dict[int, list] = {}
        for pos, region in enumerate(regions):
            window = words.window_for_lines(region.first_id, region.last_id)
            if window:
                windows[pos] = window
        if not windows:
            return list(regions)

        order = sorted(windows)
        prompt = (
            f"{EDGE_BATCH_PROMPT}\n\n"
            f"--- WORDS ---\n"
            f"{format_edge_batch([(n, windows[pos]) for n, pos in enumerate(order, 1)])}"
            f"\n--- END ---"
        )
        raw = self._call_gemini(
            prompt,
            schema=EDGE_BATCH_RESPONSE_SCHEMA,
            call_name="edges",
        )
        results = apply_batch_word_refinement(
            raw,
            [regions[pos] for pos in order],
            [windows[pos] for pos in order],
            words,
            snap_window=self._cfg.snap_window_seconds,
        )
        by_pos = dict(zip(order, results))
        refined: list[AdRegion] = []
        for pos, region in enumerate(regions):
            if pos not in by_pos:
                refined.append(region)
                continue
            updated, decision = by_pos[pos]
            self._record_decisions([decision])
            refined.append(region if updated.end <= updated.start else updated)
        return refined

    def _refine_word_edges_per_region(
        self, index: TranscriptIndex, regions: list[AdRegion]
    ) -> list[AdRegion]:
        words = WordIndex(index.segments)
        refined: list[AdRegion] = []
        for idx, region in enumerate(regions, 1):
            window = words.window_for_lines(region.first_id, region.last_id)
            if not window:
                refined.append(region)
                continue
            prompt = (
                f"{EDGE_PROMPT}\n\n"
                f"--- WORDS ---\n{format_word_window(window)}\n--- END ---"
            )
            raw = self._call_gemini(
                prompt,
                schema=EDGE_RESPONSE_SCHEMA,
                call_name=f"edge-{idx}",
            )
            updated, decision = apply_word_refinement(
                raw,
                region,
                window,
                words,
                snap_window=self._cfg.snap_window_seconds,
            )
            self._record_decisions([decision])
            if updated.end <= updated.start:
                refined.append(region)
            else:
                refined.append(updated)
        return refined

    @staticmethod
    def _parse_regions(raw_text: str) -> list[AdRegion]:
        """Backward-compatible parser used by older tests.

        Prefers ``first_id``/``last_id`` when a transcript index is not
        available by ignoring ID-only objects, and still accepts numeric
        ``start``/``end`` (including ``MM:SS`` labels).  New code should
        call :func:`parse_detection_payload` with a :class:`TranscriptIndex`.
        """
        payload = _load_json_payload(raw_text)
        items = _ads_list(payload)
        regions: list[AdRegion] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                if "start" in item and "end" in item:
                    regions.append(
                        AdRegion(
                            start=timestamp_label_to_seconds(item["start"]),
                            end=timestamp_label_to_seconds(item["end"]),
                            confidence=float(item.get("confidence", 0.8)),
                            reason=str(item.get("reason", "Detected ad")),
                            transcript_excerpt=str(
                                item.get("transcript_excerpt", "")
                            ),
                            first_id=_optional_int(item.get("first_id")),
                            last_id=_optional_int(item.get("last_id")),
                        )
                    )
            except (KeyError, TypeError, ValueError) as exc:
                console.print(
                    f"[yellow]Warning:[/] Skipping malformed detection: {exc}"
                )
        return regions


# ---------------------------------------------------------------------------
# JSON / ID parsing
# ---------------------------------------------------------------------------


def parse_detection_payload(
    raw_text: str,
    index: TranscriptIndex,
    *,
    stage: str = "detect",
) -> tuple[list[AdRegion], list[RegionDecision]]:
    """Parse a detection response into regions via transcript IDs.

    Falls back to ``start``/``end`` times only when IDs are absent, then
    still records a decision so the fallback is visible in the run log.
    """
    payload = _load_json_payload(raw_text)
    if payload is None:
        return [], [
            RegionDecision(
                action="drop",
                reason="could not parse Gemini response as JSON",
                stage=stage,
                original={"raw": raw_text[:500]},
                flags=["json_parse_error"],
            )
        ]

    regions: list[AdRegion] = []
    decisions: list[RegionDecision] = []
    for item in _ads_list(payload):
        if not isinstance(item, dict):
            continue
        region, decision = region_from_item(item, index, stage=stage)
        decisions.append(decision)
        if region is not None:
            regions.append(region)
        elif decision.action == "drop":
            console.print(
                f"[yellow]Warning:[/] Skipping detection ({decision.reason})"
            )
    return regions, decisions


def apply_verification(
    raw_text: str,
    proposed: list[AdRegion],
    index: TranscriptIndex,
) -> tuple[list[AdRegion] | None, list[RegionDecision]]:
    """Apply an accept/reject/adjust-by-ID verification payload.

    Returns ``(None, decisions)`` when the payload is unusable so the caller
    can keep the originals.  An empty list is a successful "reject all"
    (or all-filtered) result and must not be treated as failure.

    If the model omits ``reviews`` and instead returns a detection-shaped
    ``ads`` list, those IDs replace the proposal (still no free-form times).
    ``reviews: []`` with ``missed`` still keeps unreviewed proposals and
    applies recovered regions.
    """
    payload = _load_json_payload(raw_text)
    decisions: list[RegionDecision] = []
    if payload is None:
        decisions.append(
            RegionDecision(
                action="drop",
                reason="verification JSON could not be parsed; keeping originals",
                stage="verify",
                original={"raw": raw_text[:500]},
                flags=["json_parse_error"],
            )
        )
        return None, decisions

    reviews = payload.get("reviews") if isinstance(payload, dict) else None
    missed = payload.get("missed") if isinstance(payload, dict) else None
    is_verify_shape = isinstance(payload, dict) and "reviews" in payload

    if not is_verify_shape:
        # Fallback: detection-shaped ID list
        ads = _ads_list(payload)
        if ads and all(
            isinstance(item, dict) and "first_id" in item and "last_id" in item
            for item in ads
        ):
            mapped, extra = parse_detection_payload(
                json.dumps({"ads": ads}), index, stage="verify-ads-fallback"
            )
            decisions.extend(extra)
            decisions.append(
                RegionDecision(
                    action="repair",
                    reason="verify returned ads[] instead of reviews[]; used ID list",
                    stage="verify",
                    original={"count": len(mapped)},
                    flags=["verify_ads_fallback"],
                )
            )
            return mapped, decisions
        decisions.append(
            RegionDecision(
                action="drop",
                reason="verification returned no reviews; keeping originals",
                stage="verify",
                original=_preview_payload(payload),
                flags=["empty_reviews"],
            )
        )
        return None, decisions

    if not isinstance(reviews, list):
        reviews = []
    if missed is not None and not isinstance(missed, list):
        missed = []

    kept: list[AdRegion] = []
    used: set[int] = set()

    for review in reviews:
        if not isinstance(review, dict):
            continue
        action = str(review.get("action", "")).strip().lower()
        match, match_index = _match_proposed(review, proposed, used)
        if match is None:
            decisions.append(
                RegionDecision(
                    action="drop",
                    reason="review did not match a proposed region; ignored",
                    stage="verify",
                    original=review,
                    flags=["unmatched_review"],
                )
            )
            continue
        used.add(match_index)

        if action == "reject":
            decisions.append(
                RegionDecision(
                    action="drop",
                    reason=str(review.get("reason") or "rejected by verify"),
                    stage="verify",
                    original=match.to_dict(),
                    flags=["rejected"],
                )
            )
            continue

        if action == "adjust":
            new_first = review.get("new_first_id", review.get("first_id"))
            new_last = review.get("new_last_id", review.get("last_id"))
            try:
                region, flags = index.region_from_ids(
                    int(new_first),
                    int(new_last),
                    confidence=float(review.get("confidence", match.confidence)),
                    reason=str(review.get("reason") or match.reason),
                    transcript_excerpt=str(
                        review.get("transcript_excerpt") or match.transcript_excerpt
                    ),
                )
            except (TypeError, ValueError) as exc:
                decisions.append(
                    RegionDecision(
                        action="keep",
                        reason=f"adjust IDs unusable ({exc}); keeping original",
                        stage="verify",
                        original=match.to_dict(),
                        region=match,
                        flags=["adjust_failed"],
                    )
                )
                kept.append(match)
                continue
            decisions.append(
                RegionDecision(
                    action="repair",
                    reason=str(review.get("reason") or "adjusted by ID"),
                    stage="verify",
                    original=match.to_dict(),
                    region=region,
                    flags=["adjusted", *flags],
                )
            )
            kept.append(region)
            continue

        # accept or unknown → keep original (unknown = disagreement)
        if action not in {"accept", "keep", ""}:
            decisions.append(
                RegionDecision(
                    action="keep",
                    reason=f"unknown action {action!r}; keeping original",
                    stage="verify",
                    original=match.to_dict(),
                    region=match,
                    flags=["unknown_action"],
                )
            )
        else:
            accepted = match
            raw_confidence = review.get("confidence")
            if raw_confidence is not None:
                try:
                    accepted = replace(match, confidence=float(raw_confidence))
                except (TypeError, ValueError):
                    accepted = match
            decisions.append(
                RegionDecision(
                    action="keep",
                    reason=str(review.get("reason") or "accepted"),
                    stage="verify",
                    original=match.to_dict(),
                    region=accepted,
                    flags=["accepted"],
                )
            )
            match = accepted
        kept.append(match)

    # Proposals the model did not mention: keep (disagreement / omission)
    for i, region in enumerate(proposed):
        if i in used:
            continue
        decisions.append(
            RegionDecision(
                action="keep",
                reason="no review for this region; keeping original",
                stage="verify",
                original=region.to_dict(),
                region=region,
                flags=["unreviewed"],
            )
        )
        kept.append(region)

    if isinstance(missed, list):
        for item in missed:
            if not isinstance(item, dict):
                continue
            region, decision = region_from_item(item, index, stage="verify-missed")
            decisions.append(decision)
            if region is not None:
                kept.append(region)

    return kept, decisions


def region_from_item(
    item: dict,
    index: TranscriptIndex,
    *,
    stage: str,
) -> tuple[AdRegion | None, RegionDecision]:
    """Build a region from one JSON object, preferring IDs over times."""
    first_id = item.get("first_id")
    last_id = item.get("last_id")
    if first_id is not None and last_id is not None:
        try:
            region, flags = index.region_from_ids(
                int(first_id),
                int(last_id),
                confidence=float(item.get("confidence", 0.8)),
                reason=str(item.get("reason", "Detected ad")),
                transcript_excerpt=str(item.get("transcript_excerpt", "")),
            )
            action = "repair" if flags else "keep"
            return region, RegionDecision(
                action=action,
                reason=(
                    "mapped IDs "
                    + (", ".join(flags) if flags else f"#{region.first_id}–#{region.last_id}")
                ),
                stage=stage,
                original=item,
                region=region,
                flags=flags or ["id_mapped"],
            )
        except (TypeError, ValueError) as exc:
            return None, RegionDecision(
                action="drop",
                reason=f"unusable IDs {first_id!r}–{last_id!r}: {exc}",
                stage=stage,
                original=item,
                flags=["bad_ids"],
            )

    if "start" in item and "end" in item:
        try:
            region = AdRegion(
                start=timestamp_label_to_seconds(item["start"]),
                end=timestamp_label_to_seconds(item["end"]),
                confidence=float(item.get("confidence", 0.8)),
                reason=str(item.get("reason", "Detected ad")),
                transcript_excerpt=str(item.get("transcript_excerpt", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            return None, RegionDecision(
                action="drop",
                reason=f"malformed start/end: {exc}",
                stage=stage,
                original=item,
                flags=["bad_times"],
            )
        return region, RegionDecision(
            action="repair",
            reason="fell back to start/end times (no line IDs)",
            stage=stage,
            original=item,
            region=region,
            flags=["time_fallback"],
        )

    return None, RegionDecision(
        action="drop",
        reason="object has neither IDs nor start/end",
        stage=stage,
        original=item,
        flags=["malformed"],
    )


def _match_proposed(
    review: dict,
    proposed: list[AdRegion],
    used: set[int],
) -> tuple[AdRegion | None, int]:
    first = _optional_int(review.get("first_id"))
    last = _optional_int(review.get("last_id"))
    if first is not None and last is not None:
        for i, region in enumerate(proposed):
            if i in used:
                continue
            if region.first_id == first and region.last_id == last:
                return region, i
        # Explicit IDs that match nothing must not be applied to another region.
        return None, -1
    # Reviews without IDs may bind in order to the next unused proposal.
    for i, region in enumerate(proposed):
        if i not in used:
            return region, i
    return None, -1


def _load_json_payload(raw_text: str) -> Any | None:
    fence_match = re.search(
        r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw_text, re.DOTALL
    )
    json_text = fence_match.group(1) if fence_match else raw_text.strip()
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        start_idx = json_text.find("{")
        end_idx = json_text.rfind("}")
        array_start = json_text.find("[")
        array_end = json_text.rfind("]")
        candidates: list[str] = []
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            candidates.append(json_text[start_idx : end_idx + 1])
        if array_start != -1 and array_end != -1 and array_end > array_start:
            candidates.append(json_text[array_start : array_end + 1])
        for blob in candidates:
            try:
                return json.loads(blob)
            except json.JSONDecodeError:
                continue
        console.print("[yellow]Warning:[/] Could not parse Gemini response as JSON")
        return None


def _ads_list(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("ads", "regions", "detections"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return []


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _preview_payload(payload: Any) -> dict:
    if isinstance(payload, dict):
        return {k: type(v).__name__ for k, v in payload.items()}
    return {"type": type(payload).__name__}


# ---------------------------------------------------------------------------
# Utility (kept for older tests and time-fallback parsing)
# ---------------------------------------------------------------------------


def timestamp_label_to_seconds(value: float | int | str) -> float:
    """Normalize a Gemini start/end value to episode seconds.

    Accepts numeric seconds (``724``, ``724.0``, ``"724"``) and transcript
    labels such as ``12:04``, ``[12:04]``, or ``1:02:08``.
    """
    if isinstance(value, bool):
        raise TypeError("boolean is not a timestamp")
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().strip("[]")
    if not text:
        raise ValueError("empty timestamp")
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)

    parts = text.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"unrecognized timestamp: {value!r}")

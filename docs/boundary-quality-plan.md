# PodClean ad-boundary quality: investigation and plan

Status: research and planning. PRs 1–3 from section 7 (validation + artifacts, model config, ID-based protocol) are implemented in the tree, and so is the word-edge pass: after line IDs, a second call picks the first and last ad word, cuts snap to a nearby silence gap, padding defaults to 0, and the splice crossfade defaults to 80 ms. The eval harness and transcription A/B are not in this tree. The default detection and verify model is `gemini-4-hydrogen` (fallback `gemini-3.8-flash`).
Written: Thu Dec 3, 2026, Pacific time. Scratch artifacts (transcripts, clips) were in `/workspace/podclean-boundary/` (not in the repo).

Conventions: **[Fact]** is backed by a file, a log line or a measurement I ran. **[Hypothesis]** is not proven. Log citations are `/tmp/<file>:<line>`.

---

## 0. Root cause of the missed Black Friday ad (lead finding)

**Which episode.** The cleaned Dec 3 file is **8 m 52 s** long (`ffprobe`: 532.6 s). It has no 9–10 minute mark, and a speech scan of it finds no "Black Friday" text. **[Fact]** The Black Friday ad Kunal heard at 9–10 min is in the **cleaned Dec 2 episode** ("Robert Greene: I Was Fooled By A Charismatic Leader", 23 m 20 s). The Dec 3 run did have its own misses, covered in section 1. If he meant a different file, this section needs redoing.

**What is in the cleaned Dec 2 audio** (I re-transcribed the public cleaned MP3 with float32 Whisper). **[Fact]**
- Cleaned 8:33–9:46: an Indeed Sponsored Jobs read, about 73 s. It starts "Look, hiring is make or break for a business…" and ends "…this is a job for Indeed sponsored jobs."
- Cleaned 9:51–10:17: a Lowe's Black Friday read, about 26 s. It starts "Black Friday deals have landed at lows." and ends "…See associate or lowes.com for details."
- On the original timeline (the removed regions add about 66.6 s) these sit at about **9:40–10:53 (Indeed) and 10:58–11:24 (Lowe's), ±2 s**.
- I checked the mapping against the cut seams. The second cut should land at cleaned about 80.5 s. The audio shows a mid-sentence jump at 81.2 s, "…fired Doug | going back to like 2001…".

**What the run did** (`/tmp/podclean-stoic-2026-12-02.log:26-55`). **[Fact]**
- Chunk 1 returned 7 candidates and chunk 2 returned 1, so 8 merged. The verify pass then returned 4, and after the buffer re-merge 3 remained.
- Region 1: 00:40–00:51, Airbnb.
- Region 2: 01:33–02:26, reason "Merged contiguous host-read sponsor block for Indeed; Mid-roll ad break for Lowe's Black Friday deals".
- Region 3: **39:00 → 24:23 (−877 s)**, reason "Mid-roll ad break / sponsor message for Lowe's". The episode is only 24:24 long.

**Root cause, ranked.**
1. **The model recognised the sponsors but attached wrong times, and nothing validated them.** **[Fact]** The reason strings name Indeed and Lowe's. The Indeed and Lowe's ads really sit at about 9:40–11:24. Region 2 puts them at 1:33–2:26, and region 3 is inverted and out of range.
   - Region 3 reaches `AudioProcessor._extract_segments` (`processor.py`). It clamps the start to the end of the audio and removes nothing. I reproduced this on synthetic audio: an inverted region cuts nothing and duplicates the last 1 s of the episode. The ad survives.
   - The log's "totalling 46m 27s" is the sum of a negative duration. No code checks `start < end <= duration`.
   - There is no hard "chunk boundary" or "merge dropped it" explanation. The Indeed and Lowe's reads at about 9:40–11:24 lie entirely inside chunk 1 (0–15:00). They are not near the 14:00–15:00 overlap.
2. **Region 2 probably deleted real interview content.** **[Fact]** Cleaned audio jumps mid-sentence at 81 s. **[Hypothesis]** The 53 s removed at original 1:33–2:26 was interview speech and not an ad. The LLM was shown a transcript and returned the right names with wrong times.
3. **The verify pass is where the times are re-written.** **[Fact]** The final times come out of `_verify`: it sends the full transcript and the proposed JSON to Gemini and takes its rewritten list. `_verify` falls back to the originals only if the result is empty. **[Hypothesis]** I can't say whether the first pass or the verify pass introduced the bad numbers, because the raw LLM responses are never logged. 8 candidates became 4 at verify, so verify may also have dropped or merged the true 9:40 read. This is the first thing to log (P0).
4. **The model on the other end changed on Dec 1.** **[Fact, confirmed on Google's models page, 3 Dec 2026](https://ai.google.dev/gemini-api/docs/models)** `gemini-2.5-flash` is deprecated and no longer selectable in Google AI Studio. API requests to that id automatically route to `gemini-3.5-flash-lite`. **[Fact]** The failures appear on Dec 2 and Dec 3, and detection also got much faster: 4.6 s for a 24-minute episode on Dec 2, against 51.7 s for a 14-minute episode on Dec 1. That routing to flash-lite is the explanation for the speedup. Those historical logs still do not contain `model_version`, because the code did not record which model answered.

---

## 1. Worked example: Dec 3 "Most Highlighted Line In Meditations" (4 ads cut, 5m03s saved)

Source: `/tmp/podclean-stoic-2026-12-03.log:25-75`. I fetched the **cleaned** output from the S3 link and transcribed it (float32, VAD on, 120 clean English segments). The original audio can't be recovered, because the podcast host inserts different ads per download (see section 3, "dynamic ad insertion").

**What the pipeline decided.**

| # | Logged region | Reason |
|---|---|---|
| 1 | 00:00–00:51 | Airbnb |
| 2 | 05:21–09:06 (225 s) | "Ramp; Granola" |
| 3 | 13:28–13:55 | Daily Stoic store / leather edition |
| 4 | **21:47 → 13:55 (−472 s)** | Google Workspace — invalid, ran past the end |

The log says "Merged to 1 distinct region(s)" from 5 candidates, then verify returned 5. This is the same bad-time pattern as Dec 2. **[Fact]**

**What is still in the cleaned file** (cleaned time, then ≈ original time, which is cleaned + 51.5 s before the first seam). **[Fact]**

| Cleaned | Original (≈) | Content |
|---|---|---|
| 0:00–0:03 | 0:51–0:54 | "Find out how much at airbnb.com slash host." Tail of the Airbnb CTA left in. |
| 1:46–2:23 | 2:37–3:14 | Daily Stoic store / leather edition read, about 37 s, **entirely missed** |
| 2:31–3:34 | 3:22–4:25 | Ramp read, about 63 s, **entirely left in** |
| 3:34–4:28 | 4:25–5:20 | Granola read, about 54 s, left in |
| seam at 4:28 | 5:21 | Hard cut mid-sentence: "Granola has been something we've used to | do list. But one of the lessons…". The cut region started in the middle of the Granola read. |
| 8:32 → 8:52 | about 13:08–13:28 and the tail | About 17 s of non-speech audio that Whisper did not transcribe, then a 1.6 s fragment at the very end ("from talking to entrepreneurs"). **[Hypothesis]** Part of the Google Workspace ad, plus the duplicated last second from the invalid region. Not confirmed. |

So roughly 2 m 40 s of ads remained out of the 5 m 03 s removed (about a third). The log's "Ramp; Granola" region was applied at 5:21–9:06, while the Ramp and Granola audio sits at about 3:22–5:20. **[Fact]** The cut start is about 2 minutes late for those reads. **[Hypothesis]** The original ad pod ran from about 2:37 to 9:06 (store plug, Ramp, Granola and more), and the LLM only marked the latter part. I can't verify that without the original file.

**Edges look loose in two systematic ways.**
- **End edge about 3 s early.** **[Fact]** The Airbnb pre-roll end is logged at 0:52 (Nov 30), 0:51 (Dec 1), 0:51 (Dec 2), 0:51 (Dec 3). The cleaned Dec 3 file begins with the CTA line "Find out how much at airbnb.com slash host" (0:00–0:03), and the cleaned Dec 2 file has the same line right after its first seam (at about 0:39), each about 3 s long. **[Hypothesis]** The transcript shows each line as `[MM:SS]` of its start only, so the model reports the label of the last ad line as the end. That drops the final line's duration. Fixing the interface (section 6, fix F1) fixes this.
- **Start edge unstable for the same recurring creative.** **[Fact]** The same Airbnb pre-roll was cut starting 0:15 (Nov 30), 0:15 (Dec 1), 0:40 (Dec 2) and 0:00 (Dec 3). On Dec 2 the cleaned audio begins with the host already telling the Airbnb story from 0:00 to 0:39, so about 40 s of that ad's head was left in (only 0:40–0:51 was cut). On Dec 3 a start of 0:00 may clip real content. That is a 40 s spread for one ad.

---

## 2. Current configuration (what the code does today)

All **[Fact]** unless noted.

**Transcription** (`transcriber.py`, `whisper_backend.py`, `config.py`):
- faster-whisper 1.2.1 on CPU, model `large-v3-turbo`, compute type `int8` (`whisper_backend.py:backend_defaults`). `WHISPER_MODEL=large-v3-turbo` is set in `.env`.
- `vad_filter=True` and `word_timestamps=True` (config defaults). Everything else is faster-whisper defaults: `condition_on_previous_text=True`, beam 5, temperature fallback on, Silero VAD default parameters.
- Word timestamps are saved in the transcript JSON, but **detection never uses them**. `_format_transcript` prints only `int(seg.start)` as `[MM:SS]`.

**Detection** (`detector.py`):
- Model `gemini-2.5-flash` (`config.py:139`). There is **no environment variable or CLI flag to change the LLM model** and no per-run record of it. `llm_provider` (`config.py:138`) is not used anywhere.
- `client.models.generate_content(model=..., contents=prompt)` is called with **no generation config**: no temperature, no thinking setting, no JSON mime type or response schema, no seed.
- Retries: 3 attempts on 429 and 503, waiting 15 s then 30 s, then raise. There is no fallback model. `/tmp/podclean-kp-2026-12-01-attempt1.log:25-27,105` shows a 503 "high demand" after two waits that killed the run; the second attempt later succeeded.
- Chunking: 15 min chunks with 1 min overlap (`config.py:141-142`). Detection prompts are asked for "total seconds" while the transcript shows `[MM:SS]`.
- Verify pass (`verification_pass=True`): the whole episode's transcript plus the proposed regions go back to the same model, which rewrites the list. The confidence threshold is 0.6.
- Padding: `_apply_buffer` adds ±0.5 s outwards on both sides, then re-merges. Processor re-merges again with the same buffer (so regions within 1 s collapse).

**Audio** (`processor.py`): pydub; each kept slice gets a 150 ms fade-in and fade-out; slices are joined with a **300 ms crossfade** (`CROSSFADE_MS=300`); export mp3 256k (set in `.env`; code default is 192k).

**Routines**: the box's `~/.podclean/check_new_episode.py` only checks the feed. I did not inspect or change the routines' prompts.

---

## 3. Evidence summary

### 3.1 Logs available

`/tmp/podclean-stoic-2026-11-29.log` through `-12-03.log`, and `/tmp/podclean-kp-2026-12-01.log` plus `-attempt1.log`. **The Nov 22 log mentioned in the task is not on this box** (earliest is Nov 29). `~/.podclean/cache` is empty because `--cleanup` removes the transcript and audio after each run, so transcripts and raw LLM responses from past runs no longer exist.

### 3.2 Per-run table

| Run | Audio | Transcript end | Detect time | Candidates → merged → verified → final | Notes |
|---|---|---|---|---|---|
| Stoic 11-29 | 32:05 | 31:47 | 70.4 s | 5 → 5 → 5 → 3 | Region 12:44–15:16 merges three reasons across the chunk 1/2 overlap (14:00–15:00). Last region ends 31:42, but audio is 32:05. |
| Stoic 11-30 | 9:40 | — | 32.4 s | 3 → 3 → 3 → 3 | Looks sane. Airbnb 0:15–0:52. |
| Stoic 12-01 | 14:12 | — | 51.7 s | 5 → 5 → 5 → 4 | Airbnb 0:15–0:51; 7 s gap between two ads (5:40–5:47). |
| KP 12-01 attempt 1 | — | — | — | — | **503 after 2 retries, run aborted** (`:25-27`). |
| KP 12-01 | 37:12 | 37:01 | 30.1 s | chunk 1: 0, chunk 2: 2, chunk 3: 0 → 2 → 2 → 2 | Only 2 × ~30 s Stripe reads found (0:58 saved, 2.6%). For a 37-minute interview show, low recall is possible; unchecked. |
| Stoic 12-02 | 24:24 | 24:23 | **4.6 s** | 8 → 8 → 4 → 3 | **Region 3 inverted (39:00 → 24:23)**, "totalling 46m 27s". Real mid-roll ads left in. |
| Stoic 12-03 | 13:56 | 13:55 | 22.4 s | 5 → 1 → 5 → 4 | **Region 4 inverted (21:47 → 13:55)**, "totalling 57m 12s". |

### 3.3 Warnings and errors, complete list

- Only one real error: the Gemini 503 in the KP attempt-1 log. No model fallback exists.
- Pydub `SyntaxWarning` lines at the top of runs (harmless, unrelated).
- An HF Hub unauthenticated-request warning (11-29).
- **No log line warns about invalid regions** (inverted, out of range, or "totalling" longer than the episode). No log records the raw LLM output, the model that answered, chunk-boundary overlaps, or which stage changed each edge. These are the main gaps; they are why a wrong time is invisible today.
- Suspicious patterns: "Merged to 1 distinct region(s)" from 5 candidates on Dec 3 (one candidate spans the others; this is inferred, since the raw list isn't logged). The 5 → 3 and 5 → 4 drops after "Verified" are the buffer re-merge, not filtering.

### 3.4 What I measured myself

All on a **re-download** of the Dec 3 episode, which is **not the file the routine processed**. Podcasts here use dynamic ad insertion: the re-download is 604.6 s long and contains different ads from the 13:56 original. The numbers show how the transcription stack behaves; they do not reproduce the production run.

Same file, production-like settings (int8, VAD on, word timestamps):

| Run | Segments | Words | Words/min | Segments with garbage non-English text | Zero-duration words |
|---|---|---|---|---|---|
| int8, defaults, run 1 | 78 | 1,193 | 121 | 28 | 38% |
| int8, defaults, run 2 (identical settings) | 201 | 1,027 | 104 | 35 | 14% |
| int8, VAD off | 131 | 618 | 59 | 23 | 26% |
| int8, `condition_on_previous_text=False` | 67 | 812 | 83 | 16 | 13% |

- **[Fact]** Two identical runs gave 78 and 201 segments. Segment boundaries are not reproducible. The text contains garbage such as `ustomHYUN` and Cyrillic/Korean fragments, and many segments exceed 15 s (up to 25–30 s). Production logs show about 175–190 words/min for similar shows, so the garbled runs lost a lot of speech.
- **[Fact]** A 60 s clip from the same file was clean at float32 and mostly clean at int8, but int8 dropped about 12 s of speech (39–51 s) and mis-heard a few words.
- **[Fact]** The float32 + `condition_on_previous_text=False` run on the cleaned Dec 3 file (a different file) gave clean English with sensible segmentation.
- **Limits.** I ran two jobs at once on 8 cores, and I did not run int8 and float32 on the same full file, so I cannot attribute the garbling cleanly to int8 versus long-form decoding drift. I also don't know how clean the production transcripts were, because they are deleted. **[Hypothesis]** int8 plus `condition_on_previous_text=True` over a long file is unstable and hurts both the text the LLM sees and the timestamps. This needs the A/B in section 5.

### 3.5 Code-level findings that hurt edge precision

1. **Timestamp interface** (`detector.py:_format_transcript`). The LLM sees `[MM:SS]` of segment start only, to the whole second. It must invent start/end in seconds. This is the cause of unit errors (21:47 for 13:07 = digits copied; likewise 39:00 for 23:40) **[Hypothesis, matches digits: 1307 s = 13:07, 2340 s = 23:40]**, hallucinated times, and the end-edge-too-early pattern. The Sep 20 prompt change (`3292fbd`) added more "convert to seconds" instructions because this was already happening.
2. **No validation anywhere.** `_parse_regions`, `_merge_regions`, `_apply_buffer` and `AudioProcessor.process` never check `start < end`, `end <= duration`, or minimum/maximum length.
3. **Verify pass** rewrites all times using the full transcript in one call with no segment IDs, so it can undo good edges. Its output replaces the original regions unless empty.
4. **Chunking.** Chunks overlap by 1 min; each region is merged only if the intervals strictly overlap (`<`, not `<=`), so regions that exactly touch are not merged by the detector and are only merged later by the buffer re-merge. **[Hypothesis]** The Nov 22 pair `08:35–09:40` and `09:40–11:01` is this case. For an ad straddling the overlap, each chunk sees a partial ad and the union gets whatever ends the model chose. There is no check that an ad touching a chunk's edge is complete. The Nov 29 region at 12:44–15:16 straddles the 14:00–15:00 overlap and merged three reasons. **[Fact]**
5. **Padding and crossfade work against precision.** The ±0.5 s buffer widens every cut into content. The 300 ms crossfade consumes another 300 ms across each join (I measured 0.3 s lost per join). Combined with 150 ms fades, each cut can eat 0.8–1.3 s around the edge. Nothing snaps to silence.
6. **Word timestamps are collected but unused**, so the finest edge resolution available is a segment, typically 3–6 s long (the median was 3.1 s and p90 18 s in the run above).
7. **Model never pinned or recorded**, no temperature or JSON mode, no model fallback.
8. **Audio cleanup deletes the evidence.** The cached transcript and the original audio are deleted per run.
9. **Duplicate tail bug** for inverted or out-of-range regions (reproduced): the final 1 s of audio is appended twice.

---

## 4. Which stage causes each error (attribution method)

Kunal's hunch is that the problem is either transcription or detection. From the evidence so far, **the large misses (tens of seconds to minutes) are detection/protocol errors** and not transcription granularity (segment median 3 s). The small 1–4 s residue at the ends may be a mix. The plan needs to separate these per edge.

For each labeled edge there is a true time `T`, the pipeline's final cut `F`, and intermediate values. Define:

- `E_total = F − T`.
- **Transcript floor** `E_tr = nearest_available_boundary(T) − T`. The available boundaries are segment edges (and word edges, for the word-level variant). This is the smallest error any LLM could reach on this transcript.
- **Clock error** `E_clk`: compare the production transcript's word times to an independent forced alignment (a second Whisper run at float32 with `condition_on_previous_text=False`, or a CTC forced aligner) for the same audio. Large `E_clk` means the transcript's clock is wrong.
- **Text error**: word error rate in a ±30 s window around each edge against a human-corrected reference. High WER near an edge means the LLM couldn't see where the ad starts or ends.
- **LLM choice error** `E_llm = LLM_edge − nearest_available_boundary(T)` in segment-index space: how many segments off.
- **Validity error**: the region is inverted, out of range, shorter than 10 s, or longer than 240 s.
- **Post-processing error** `E_post = F − LLM_edge_after_merge`, i.e. padding, merge and crossfade effects.

**Classification rule per edge** (order matters):
1. `Validity` if the LLM output is invalid, regardless of anything else.
2. `Transcription` if `|E_tr| ≥ 0.5 × |E_total|`, or `|E_clk| > 1 s`, or WER around the edge > 25%.
3. `LLM boundary` if the picked segment index differs from the true one by ≥ 1 and the first three do not apply.
4. `Post-processing` if `|E_post| ≥ 0.5 × |E_total|`.
5. Otherwise `within tolerance`.

Report counts and mean seconds by stage; the headline is "what share of the edge-seconds is each stage". The oracle runs make this concrete:
- **Oracle-LLM run**: feed the true edges, snapped to the nearest segment boundary, through merge, buffer and the cutter. The remaining error is transcript granularity plus post-processing.
- **Oracle-transcript run**: use a hand-corrected transcript with word timing, keep the real LLM. The remaining error is the LLM stage.

---

## 5. Strategy

### 5.1 Diagnose a specific bad cut (build first, 1–2 days)

New CLI: `podclean inspect <run-dir> [--region N]`. It needs the run artifacts described in P0.

For each region it should dump:
- the transcript lines (with segment IDs and word-level times) for ±30 s around each edge;
- what each stage emitted: chunk output, merged, verified, post-threshold, post-buffer, processor-merged;
- the raw LLM JSON for that chunk and the verify call (with model name and token counts);
- WAV snippets of ±6 s around each final edge before and after the cut (ffmpeg), plus a silence profile (`ffmpeg silencedetect`) so a reviewer can hear and see how far the cut is from a pause;
- flags: inverted, out of range, touches chunk boundary, touches another region within 2 s, length < 20 s or > 240 s, `reason` with more than two sponsors, confidence < 0.8.

### 5.2 Ground truth and metrics (measure, 2–3 days plus labeling time)

**Label set.** 12–15 episodes: 8 Daily Stoic (including Nov 29, Dec 2 and Dec 3 in the cleaned form above, plus short and long ones), 4 Knowledge Project (host-read and mid-roll heavy), and 2–3 other shows if Kunal wants wider coverage. **Pin the audio**: ads are dynamically inserted, so save each exact file at run time (about 15–40 MB each) under `~/.podclean/eval/audio/` and checksum it. The already-cleaned Dec 2 and Dec 3 files can double as fixtures for "ads that must be removed" (leftover ads are known and listed in sections 0 and 1).

**Pre-labeling.** A float32 word-level transcript plus a script proposes candidate edges (sponsor phrases). A human (Kunal, or me with audio clips) confirms or corrects each edge to ±0.25 s using the snippet player from `inspect`. Budget about 5 min per episode.

**Label schema** (`eval/labels/<episode_id>.json`):
```json
{"episode_id": "...", "audio_sha256": "...", "duration_s": 836.0,
 "ads": [{"start": 157.2, "end": 194.1, "kind": "host_read|dynamic_insert|self_promo",
          "sponsor": "...", "notes": "end includes 'Check it out'"}]}
```

**Metrics** (per edge, matched to the nearest true edge of the same type within 30 s; unmatched predictions and unmatched truths count separately):
- signed start error `S_err = pred_start − true_start`, signed end error `E_err = pred_end − true_end` (negative start error means cutting real content, positive means ad left in);
- share of edges within ±1 s, ±2 s and ±5 s;
- **content lost (s)**: seconds of true non-ad audio inside predicted cuts;
- **ad left in (s)**: seconds of true ad audio outside predicted cuts;
- region-level precision and recall by overlap seconds, and whole-ad misses (zero overlap);
- invalid-region rate; crossfade/padding loss in seconds;
- stage attribution counts (section 4);
- LLM cost (tokens in/out, USD) and latency per episode;
- run-to-run variance: repeat each config 3 times with the same transcript and report the spread of edges.

**Harness.**
- `podclean eval run --labels eval/labels --config <name> --out eval/runs/<ts>-<config>` transcribes once (cached per audio hash and Whisper config) and re-runs detection per config, so detection experiments reuse the same transcripts.
- `podclean eval report <run-dir>` prints a table and writes `metrics.json`.
- `podclean eval compare <runA> <runB>` shows paired per-edge deltas and a win/loss count.
- `podclean eval attribute <run-dir>` produces the stage breakdown.
- **Regression tracking in production**: every real run appends one JSON line to `~/.podclean/metrics.jsonl`: episode id, audio sha, model name and version, config hash, per-region edges with flags, invalid count, ad seconds removed, detection latency, tokens. A weekly check flags runs with any invalid region, a region longer than 240 s, ad time over 40% of the episode, or edges that moved a lot versus the previous episode of the same show.

### 5.3 A/B: current model versus a stronger or higher-reasoning model

Same transcripts, same label set, same prompt, same chunking. Change only model and reasoning setting, then (separately) test the improved protocol from F1 with each model. Run each config 3 times.

| Config | Model string | Reasoning | Why |
|---|---|---|---|
| A0 | `gemini-2.5-flash` as coded on Dec 1 | default | Historical baseline. Google's models page now confirms this id auto-routes to `gemini-3.5-flash-lite`. |
| A1 | `gemini-3.5-flash-lite` | default | What Google says A0 now routes to. Confirms whether A0 = A1. |
| A2 | `gemini-3.8-flash` | default and a higher thinking level | Mid-tier stronger model. |
| A3 | `gemini-4-neon` | default and higher | Higher-end. |
| A4 | `gemini-4-carbon` | high | Upper bound ("is it solvable at all?"). |

Pricing seen on Google's page today **(external source, verify before spending)**, per 1M tokens, input / output including thinking: `gemini-3.5-flash-lite` $0.30 / $2.50; `gemini-3.8-flash` $0.75 / $3.75 through Dec 31, 2026, then $1.50 / $7.50; `gemini-4-neon` $3 / $15; `gemini-4-carbon` $4 / $20.

Cost estimate **(my arithmetic, a rough estimate)**: one 37-minute episode is about 32k input tokens across 3 chunk calls plus 1 verify call (about 3k prompt + 3–9k transcript per call), plus about 1–2k visible output and roughly 2–10k thinking tokens. That gives about **$0.02 (3.5 flash-lite), $0.04–0.08 (3.8 flash), $0.15–0.20 (Neon), $0.20–0.30 (Carbon)** per episode. Daily Stoic episodes are shorter, so roughly half that. The whole A/B (14 episodes × 5 configs × 3 repeats) is on the order of **$20–40** at the top end and under $5 for the cheaper models. Latency: measure it in the harness. Production today has been 4.6–70 s per episode for detection (section 3.2), driven by transcript length and retries.

**Decision rule.** Pick the cheapest config that reaches ≥ 90% of edges within ±2 s, **zero invalid regions**, content lost ≤ 5 s per episode, and ad left in ≤ 10 s per episode, with run-to-run spread < 1 s. Two sub-results matter most: (1) does a stronger model fix the invalid or out-of-range times at all, or does only the index-based protocol fix them, and (2) does higher reasoning help edge placement or only add latency and cost. **[Hypothesis]** Index-based output will remove most of the gain a stronger model would give on unit errors, and a stronger model will mainly help recall on subtle host-reads. The A/B tests that. Note from Google's migration notes: newer models drop sampling parameters (temperature) and use `thinking_level` in place of `thinking_budget`, so the code must set generation config per model family.

A separate cheap experiment: **audio-in verification**. Send only a 20–30 s audio clip around each proposed edge to a multimodal Gemini model and ask for the exact edge. This tests whether bypassing Whisper for the last step beats text-only refinement. It should be run only on the labeled set first.

**Transcription A/B** (same labeled audio, same LLM config): (T0) current int8, defaults; (T1) int8 with `condition_on_previous_text=False`; (T2) float32 with `condition_on_previous_text=False`; (T3) T2 with tuned VAD (`min_silence_duration_ms`, `speech_pad_ms`) and `hallucination_silence_threshold`; (T4) `large-v3` full. Measure runtime on this 8-core box (float32 took about 24 s per 60 s of audio at 8 threads in my test, so a 37-minute episode is roughly 15 min, which fits inside the 7 AM and 8 AM routines but not for free), WER near edges, zero-duration words, segment count variance across 3 runs, and end-to-end edge error.

---

## 6. Fixes, ranked by expected impact versus effort

| Rank | Fix | Impact | Effort | Addresses |
|---|---|---|---|---|
| F0 | **Validate and log** (P0): drop or repair regions with `start >= end`, `end > duration`, `start < 0`, length < 10 s or > 300 s; fail loudly or re-ask; fix the duplicate-tail bug; log model name, tokens and raw responses; write per-run artifacts | High (stops silent misses and content deletion) | S, hours | Section 0 root cause 1; evidence gap |
| F1 | **Index-based LLM interface**: number every transcript line with an ID and show both start and end times (`[#41 02:37.2–02:41.0]`); the LLM returns `first_id` and `last_id` only; code converts IDs to times. Optionally render at word level inside edge windows | Very high (removes unit errors, hallucinated times, the ~3 s early end edge; makes the verify pass safe) | M, 1–2 days | Section 3.5 items 1–3 |
| F2 | **Pin model and generation config**: `LLM_MODEL` env var and CLI flag; JSON mime type plus response schema; temperature 0 where supported; the model/version recorded in every log line; fallback to a second model on 503 | High | S | Section 0 root cause 4; 503 abort |
| F3 | **Second-pass edge refinement**: for each region, a tight window (±20–30 s) with word-level timestamps and line IDs around each edge; ask for the last non-ad word and first ad word; reconcile with pass 1 | High for the 1–4 s edge errors | M | Loose edges |
| F4 | **Transcription settings**: `condition_on_previous_text=False`, float32 or int8_float16 if time allows, tuned VAD, pinned decoding; reject or retry segments with non-Latin garbage or zero-duration word runs | Medium to high (needs the T-series A/B first) | M | Section 3.4 |
| F5 | **Snap to silence**: within ±1.0–1.5 s of each edge pick the lowest-energy 50–150 ms window (ffmpeg `silencedetect` or energy VAD), preferring pauses between words; never move more than the limit | Medium (cleaner cuts and fewer clipped words; will not fix wrong times) | S–M | Section 3.5 item 5 |
| F6 | **Asymmetric padding and crossfade**: no outward padding on the ad start unless snapped; small (~0.1–0.2 s) inward margin on the end; replace the 300 ms crossfade plus 150 ms fades with a 30–80 ms equal-power crossfade at silence | Medium | S | Section 3.5 item 5 |
| F7 | **Chunk handling**: merge touching regions (`<=`), 2–3 min overlap, and for any region within 90 s of a chunk edge, re-run detection on a window centered on it | Medium (matters for long KP episodes) | S–M | Section 3.5 item 4 |
| F8 | **Verify pass redesign**: operate on IDs and return only accept / reject / extend-by-ID; never rewrite times; keep the original on disagreement and log it | Medium | S–M | Section 0 root cause 3 |
| F9 | **Model upgrade** (A/B result): switch if the decision rule favors it | Unknown until measured | S | Kunal's question |
| F10 | **Retain audio and transcripts** for 14 days under `~/.podclean/runs/`, even with `--cleanup` (about 15–60 MB per episode) | Enables everything above | S | Evidence loss |

---

## 7. What a Cursor cloud coding agent can implement as PRs, and in what order

The agent works from the repo with mocked LLM responses and checked-in transcript fixtures. It does **not** have the audio or the Gemini key, so anything that needs real audio, real labels, or live model calls runs on the box afterwards.

1. **PR 1: F0 + F10 + metrics line.** Region validation and repair, duplicate-tail fix, run artifacts under `~/.podclean/runs/<ts>/` (transcript JSON, raw LLM responses, each stage's regions, model name, tokens), `~/.podclean/metrics.jsonl`. Unit tests with inverted and out-of-range regions (the Dec 2 and Dec 3 cases). Fully testable offline.
2. **PR 2: F2.** `LLM_MODEL` env var and `--llm-model` option, generation config per model family, JSON schema output, fallback on 503. Mocked-client tests.
3. **PR 3: F1 + F8.** Line IDs with start and end times in the prompt, ID-based responses, converter back to times, verify pass limited to accept/reject/extend by ID. The largest behavioral change; tests use fixture transcripts and canned LLM replies.
4. **PR 4: eval harness** (`podclean eval run/report/compare/attribute`, label schema, `inspect`, snippet export, label pre-proposal script). Uses synthetic fixtures for tests. Then **on the box**: Kunal and I label 12–15 episodes, and I run the baseline.
5. **PR 5: transcription experiments** (T-series configs as named profiles, per-run determinism checks). Run the A/B on the box.
6. **PR 6: F3 + F5 + F6.** Edge refinement pass, silence snapping, padding and crossfade changes. Needs the harness to prove it helps (accept only if ±2 s share and content-lost metrics improve).
7. **PR 7: F7 + any model switch from the A/B.**

Suggested order of work on the box in parallel: start collecting pinned audio and transcripts now (PR 1 behavior), since each day of runs adds fixtures.

---

## 8. Open questions and caveats

- Which run Kunal heard: the cleaned Dec 2 episode matches his description (9–10 min, Black Friday ad), the cleaned Dec 3 file does not. Confirm with him.
- `gemini-2.5-flash` auto-routing to `gemini-3.5-flash-lite` is **[Fact]** on [Google's models page](https://ai.google.dev/gemini-api/docs/models) as of 3 Dec 2026, and it explains the Dec 1 detection speedup. The historical runs still have no `model_version` field, so the routed id was not observed in those logs.
- The reading that the unit errors are digit-copying (21:47 ↔ 13:07, 39:00 ↔ 23:40) is **[Hypothesis]** based on the digits matching; raw responses were not logged.
- Whisper observations are from a re-download and two concurrent runs; treat them as pointers to test, not conclusions.
- The Nov 22 example from the task could not be verified: no log for that date exists on the box.
- The estimated costs in section 5.3 are my arithmetic from public list prices, not billing data.

## Appendix: scratch files (outside the repo)

`/workspace/podclean-boundary/`: `tx_*.json` (Whisper outputs: vad, default2, nocond, novad, clean_f32, dec2_slice), `clean_dec2.mp3` and `clean_dec3.mp3` (downloaded cleaned outputs from the public S3 links), `ep.mp3` (Dec 3 re-download), `tx*.py` scripts.

# AGENTS.md

Notes for coding agents working in this repo. User-facing setup lives in the README; this file is the invariants that are easy to break.

## What this is

PodClean is a Python 3.11+ CLI (`podclean`) that removes spoken podcast ads:

1. Transcribe with mlx-whisper (Apple Silicon) or faster-whisper (elsewhere). Word timestamps stay on and are stored on each segment.
2. Detect ads with Gemini in one call by default (chunk only above a duration/token threshold).
3. Verify, then refine each region to the first and last ad word.
4. Cut with pydub. Snap each edge to a nearby silence gap, then join with a short crossfade.

The command is installed on `PATH` with `uv tool install` / `pipx`. Daily routines call the existing `file` and `feed` flags, including `--upload` and `--cleanup`. Keep that CLI backward compatible. New behavior belongs behind existing flags, env vars, or optional new flags with defaults that match today's behavior.

## Commands

From the checkout, with no Gemini key and no audio:

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

`faster-whisper` is not installed in every environment. Tests that need it skip. Do not add a live Gemini call or a checked-in episode to the default suite.

Prompts and format tables are Python modules (`detector.py`, `formats.py`). A wheel must not depend on extra package-data files.

## Detection contract

After line IDs are chosen, one batched call (`podclean/edges.py`, call name `edges`) shows each region as `=== REGION N ===` with the words on its lines plus a few neighbors, each with a stable word index. The model returns `{"edges": [{"region", "first_word_id", "last_word_id"}]}` and only `first_word_id` / `last_word_id` per region; each entry is validated against its own region's word list, so a bad or missing entry keeps only that region's line bounds. `EDGE_REFINE_MODE=per-region` keeps the older one-call-per-ad path (`edge-N`). Typical episode: detect + verify + edges = 3 Gemini calls (1 with no ads, 2 if verify rejects all). `AdDetector.gemini_call_summary()` and the run `meta.json` (`gemini_calls`, `gemini_requests`) report the per-episode count. Retries on 429-rate-limit/503, timeouts, and dropped connections wait `LLM_RETRY_WAITS` (default `15,30,60`) before falling back. `LLM_TIMEOUT_SECONDS` (default 600) is passed to `genai.Client` as `http_options.timeout` in milliseconds. Cut start is that word's start; cut end is that word's end. An invalid reply keeps the line bounds. The model still must not emit raw seconds.

The model sees numbered lines with **start and end** times:

```text
[#41 02:37.2–02:41.0] this episode is brought to you by Acme
```

It returns `first_id` / `last_id` (JSON schema). Code maps those IDs to word-bounded times in `transcript.py`. Free-form seconds are a logged fallback only, then still sanitized. Do not go back to asking the model for raw seconds.

The verify pass may only `accept`, `reject`, or `adjust` by ID, plus optional `missed` recoveries.

- `apply_verification` returns `None` when the payload is unusable. The caller keeps the pre-verify regions.
- An empty list is a successful "reject all". Do not treat it as failure.
- `reviews: []` still keeps unreviewed proposals and still applies `missed`.
- A review with explicit IDs that match nothing is ignored. It must not bind the next unused region.
- IDs are 1-based and stable for the whole episode, including chunk overlap.

## Regions and the cutter

Invalid regions never reach the cutter silently. `sanitize_regions` drops NaN, `start >= end`, and unusable out-of-range spans, and warns. Do not swap inverted times; those pairs are not trustworthy.

`BUFFER_SECONDS` defaults to `0`. `AdDetector` applies it once, as endpoint padding, after the word-edge step. `AudioProcessor._merge_ad_regions` uses the same value only as adjacency slack. Do not pad again there.

`AudioProcessor` then snaps each edge to the nearest low-energy frame (default −40 dBFS) inside about ±`SNAP_WINDOW_SECONDS` (default 1). The search stops at the neighboring non-ad word and does not land inside a word. Splices use `CROSSFADE_MS` (default 80). `FADE_IN_MS` and `FADE_OUT_MS` default to 0; they fade the file ends, not the joins.

An inverted region must not clamp to EOF and then append the last ~1s. `tests/test_processor.py` covers that on synthetic audio.

## Models

Default detection and verify model is `gemini-4-hydrogen` (stable, not a preview or `*-latest` alias). Google recommends it for new projects. Gemini 4 has no Flash model. Fallback after 429/503 retries is `gemini-3.8-flash`. Default thinking level is `medium`, which Hydrogen accepts (`low`, `medium`, `high`, `xhigh`). Hydrogen's own default is `high`; we still send `medium` unless overridden. `minimal` is moved to `low`. On the 3.8 fallback, `xhigh` is moved to `high`. Send `thinking_level` and JSON schema, and omit temperature unless the user set one. Gemini 2.5 does not get `thinking_level`.

`google-genai` must stay at `>=1.40` (that is what exposes `thinking_level`). Log `model_version` and token usage. `gemini-2.5-flash` auto-routes to `gemini-3.5-flash-lite`; do not use it.

Config: `LLM_MODEL`, `LLM_FALLBACK_MODEL`, `LLM_THINKING_LEVEL`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`, plus `--llm-model`, `--llm-fallback-model`, `--llm-thinking-level`, `--llm-temperature`. An invalid temperature must fail `Config.validate()`, not be ignored. Detect chunking: `DETECT_CHUNK_THRESHOLD_MINUTES` (default 180), `DETECT_CHUNK_THRESHOLD_TOKENS` (default 200000), `CHUNK_DURATION_MINUTES` (15), `CHUNK_OVERLAP_MINUTES` (1). Retry waits come from `LLM_RETRY_WAITS` (`Config.llm_retry_waits`, default `15,30,60`; `0` disables retries). HTTP timeout is `LLM_TIMEOUT_SECONDS` (`Config.llm_timeout_seconds`, default 600; `0` disables). Daily-quota 429s skip retries on that model and fall back or fail fast; do not hammer a model that is out of daily quota. Timeouts and dropped connections retry like 503s.

## Artifacts and cleanup

Each `file` / `feed` run writes `~/.podclean/runs/<id>/` (`runlog.py`): transcript, raw LLM request/response, answering model, tokens, stage JSON, and `decisions.jsonl`. `--cleanup` does not delete that folder.

`--cleanup` deletes large audio this run created (a new RSS download, and the cleaned output only after upload). After a full `feed` run, cache-dir audio and its sidecar transcript are deleted together so dynamic ad insertion cannot reuse a stale transcript. The run folder keeps the archival copy. Sidecars next to a local `file` input (outside the cache dir) stay.

`PODCLEAN_RETENTION_DAYS` defaults to 14. A negative value disables pruning. `0` still prunes completed runs. Directories touched in the last hour are kept so an in-progress run is not deleted. `RunLog.create` must reserve a unique directory (`mkdir`, not `exist_ok` on a colliding name).

## Layout

| Path | Role |
|------|------|
| `podclean/cli.py` | Click commands, pipeline, cleanup |
| `podclean/config.py` | Env and `.env` layering |
| `podclean/transcriber.py`, `whisper_backend.py` | Backend selection |
| `podclean/detector.py` | Prompts, single-call detect, chunk fallback, verify, word-edge call |
| `podclean/edges.py` | Word-index refinement and silence snap |
| `podclean/gemini.py` | SDK client, schema, retries |
| `podclean/transcript.py` | Line IDs and time mapping |
| `podclean/regions.py` | Validation and merge |
| `podclean/processor.py` | Cut, crossfade, export |
| `podclean/runlog.py` | Per-run artifacts and retention |
| `docs/run-artifacts.md` | Artifact layout |
| `docs/boundary-quality-plan.md` | Diagnosis; later items are not this tree's job unless asked |

## Do not

- Commit `.env`, API keys, episode audio, or real transcripts.
- Change `--cleanup` so it deletes `~/.podclean/runs/` or a local input file.
- Put show names, host names, or real sponsors in the prompts. They are show-agnostic.
- Widen `av` to PyAV 19 while faster-whisper still passes `metadata_errors` to `av.open()`.

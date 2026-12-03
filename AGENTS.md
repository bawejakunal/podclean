# AGENTS.md

Notes for coding agents working in this repo. User-facing setup lives in the README; this file is the invariants that are easy to break.

## What this is

PodClean is a Python 3.11+ CLI (`podclean`) that removes spoken podcast ads:

1. Transcribe with mlx-whisper (Apple Silicon) or faster-whisper (elsewhere). Word timestamps are required.
2. Detect ads with Gemini over chunked transcript lines.
3. Verify, then merge.
4. Cut with pydub (crossfade) and export.

The command is installed on `PATH` with `uv tool install` / `pipx`. Daily routines call the existing `file` and `feed` flags, including `--upload` and `--cleanup`. Keep that CLI backward compatible. New behavior belongs behind existing flags, env vars, or optional new flags with defaults that match today's behavior.

## Commands

From the checkout, with no Gemini key and no audio:

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

`faster-whisper` is not installed in every environment. Tests that need it skip. Do not add a live Gemini call or a checked-in episode to the default suite.

Prompts and format tables are Python modules (`detector.py`, `formats.py`). A wheel must not depend on extra package-data files.

## Detection contract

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

`AdDetector` applies `buffer_seconds` once, as endpoint padding. `AudioProcessor._merge_ad_regions` uses the same buffer only as adjacency slack when merging neighbors. Do not pad again there.

An inverted region must not clamp to EOF and then append the last ~1s. `tests/test_processor.py` covers that on synthetic audio.

## Models

Default detection model is `gemini-3.8-flash` (stable Flash, not flash-lite, not a preview or `*-latest` alias). Fallback after 429/503 retries is `gemini-3.6-flash`. Default thinking level is `medium`, which `gemini-3.8-flash` accepts (`low`, `medium`, `high` only; `minimal` is moved to `low` and `xhigh` to `high`). On Gemini 3 and 4, including `gemini-4-hydrogen`, send `thinking_level` and JSON schema, and omit temperature unless the user set one. Gemini 2.5 does not get `thinking_level`.

`LLM_MODEL=gemini-4-hydrogen` is supported for an A/B and is not the default. Hydrogen accepts `low`, `medium`, `high`, and `xhigh` (its own default is `high`; we still send `medium` unless overridden) and the same JSON schema. Gemini 4 has no Flash model.

`google-genai` must stay at `>=1.40` (that is what exposes `thinking_level`). Log `model_version` and token usage. `gemini-2.5-flash` auto-routes to `gemini-3.5-flash-lite`; do not use it.

Config: `LLM_MODEL`, `LLM_FALLBACK_MODEL`, `LLM_THINKING_LEVEL`, `LLM_TEMPERATURE`, plus `--llm-model`, `--llm-fallback-model`, `--llm-thinking-level`, `--llm-temperature`. An invalid temperature must fail `Config.validate()`, not be ignored.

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
| `podclean/detector.py` | Prompts, chunking, verify |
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

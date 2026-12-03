# Run artifacts

Every `podclean file` / `podclean feed` invocation creates a folder:

```
~/.podclean/runs/<YYYYMMDDTHHMMSSZ>_<slug>/
  meta.json              # model, thinking level, Whisper backend, timings
  transcript.json        # Whisper segments with word timestamps
  metrics.json           # one-run summary (also appended to ~/.podclean/metrics.jsonl)
  decisions.jsonl        # keep / repair / drop per region, per stage
  llm/
    chunk-1-request.txt
    chunk-1-response.txt
    chunk-1-meta.json    # model, model_version, token usage
    verify-request.txt
    verify-response.txt
    verify-meta.json
  stages/
    chunk-1.json
    chunk-candidates.json
    merged.json
    verified.json
    filtered.json
    final.json
```

## What survives `--cleanup`

`--cleanup` still deletes large audio this run created (a new RSS download, and the cleaned output once it has been uploaded). It does **not** delete:

- this run folder
- the sidecar / cache transcript JSON (so a later run can skip Whisper)

Old run folders are pruned at the start of the next run when they are older than `PODCLEAN_RETENTION_DAYS` (default 14).

## Boundary protocol

The LLM never emits free-form seconds. Each transcript line is printed as:

```
[#41 02:37.2–02:41.0] this episode is brought to you by Acme
```

Detection returns `first_id` / `last_id`. Code maps those IDs to word-bounded start/end times. The verify pass may only `accept`, `reject`, or `adjust` by ID (plus optional `missed` recoveries).

Invalid regions (`start >= end`, out of range, NaN) are dropped with a warning and never reach the cutter.

## Settings

| Variable / flag | Default | Purpose |
|-----------------|---------|---------|
| `LLM_MODEL` / `--llm-model` | `gemini-3.5-flash` | Detection model (Gemini 3.5 Flash, **not** flash-lite) |
| `LLM_FALLBACK_MODEL` / `--llm-fallback-model` | `gemini-3.8-flash` | Used after 429/503 retries |
| `LLM_THINKING_LEVEL` / `--llm-thinking-level` | `medium` | Gemini 3+ thinking level |
| `LLM_TEMPERATURE` / `--llm-temperature` | unset | Sent on Gemini 2.5; omitted on 3+ unless you set it |
| `PODCLEAN_RUNS_DIR` | `~/.podclean/runs` | Artifact root |
| `PODCLEAN_RETENTION_DAYS` | `14` | Age after which run folders are deleted |
| `PODCLEAN_METRICS_PATH` | `~/.podclean/metrics.jsonl` | Append-only metrics |

After `uv tool install` / `uv tool upgrade podclean`, copy any new keys from `.env.example` into `~/.config/podclean/.env`. Existing `GEMINI_API_KEY` and Whisper settings keep working; no flag changes are required for daily `podclean feed … --upload --cleanup` routines.

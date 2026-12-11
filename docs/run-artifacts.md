# Run artifacts

Every `podclean file` / `podclean feed` invocation creates a folder:

```
~/.podclean/runs/<YYYYMMDDTHHMMSSZ>_<slug>/
  meta.json              # model, thinking level, Whisper backend, timings
  transcript.json        # Whisper segments with word timestamps
  metrics.json           # one-run summary (also appended to ~/.podclean/metrics.jsonl)
  decisions.jsonl        # keep / repair / drop per region, per stage
  llm/
    detect-request.txt       # full-episode detect (typical)
    detect-response.txt
    detect-meta.json         # model, model_version, token usage
    chunk-1-request.txt      # only when the episode exceeds the chunk threshold
    chunk-1-response.txt
    chunk-1-meta.json
    verify-request.txt
    verify-response.txt
    verify-meta.json
    edges-request.txt        # one batched word-edge call for every region
    edges-response.txt
    edges-meta.json
    edge-1-request.txt       # only with EDGE_REFINE_MODE=per-region
    edge-1-response.txt
    edge-1-meta.json
  stages/
    detect.json              # or chunk-1.json, chunk-2.json, …
    chunk-candidates.json
    merged.json
    verified.json
    filtered.json
    word-edges.json
    final.json
```

## What survives `--cleanup`

`--cleanup` still deletes large audio this run created (a new RSS download, and the cleaned output once it has been uploaded). It does **not** delete this run folder.

After a full `feed` run, the cache-dir audio and its sidecar transcript are also deleted (`_cleanup_cache`) so a later download of the same enclosure URL cannot reuse a stale transcript from dynamic ad insertion. An archival copy of the transcript lives in this run folder. Sidecars next to a local `file` input (outside the cache dir) are left in place.

Old run folders are pruned at the start of the next run when they are older than `PODCLEAN_RETENTION_DAYS` (default 14). A negative value disables pruning. Directories touched in the last hour are never pruned, so an in-progress run cannot be deleted by another invocation.

## Boundary protocol

The LLM never emits free-form seconds. Each transcript line is printed as:

```
[#41 02:37.2–02:41.0] this episode is brought to you by Acme
```

Detection returns `first_id` / `last_id`. One more call then returns `first_word_id` / `last_word_id` for every region, each from that region's own word list (the lines plus a few neighbors). `EDGE_REFINE_MODE=per-region` makes one call per region instead. Code maps those indexes to word start/end times. An invalid word reply keeps the line bounds. The verify pass may only `accept`, `reject`, or `adjust` by line ID (plus optional `missed` recoveries). The cutter then snaps each edge to a nearby silence gap (`SNAP_WINDOW_SECONDS`, default 1) and joins with `CROSSFADE_MS` (default 80). `BUFFER_SECONDS` defaults to 0.

Invalid regions (`start >= end`, out of range, NaN) are dropped with a warning and never reach the cutter.

## Settings

| Variable / flag | Default | Purpose |
|-----------------|---------|---------|
| `LLM_MODEL` / `--llm-model` | `gemini-4-hydrogen` | Detection and verify model |
| `LLM_FALLBACK_MODEL` / `--llm-fallback-model` | `gemini-3.8-flash` | Used after 429/503, timeout, or disconnect retries |
| `LLM_TIMEOUT_SECONDS` | `600` | Per-request HTTP timeout for Gemini (`0` disables) |
| `LLM_THINKING_LEVEL` / `--llm-thinking-level` | `medium` | Valid on Hydrogen (`low`/`medium`/`high`/`xhigh`) and on 3.8 Flash (`low`/`medium`/`high`) |
| `LLM_TEMPERATURE` / `--llm-temperature` | unset | Omitted on Gemini 3 and 4 (including Hydrogen) unless you set it; sent on Gemini 2.5 |
| `DETECT_CHUNK_THRESHOLD_MINUTES` | `180` | Detect stays one call until the episode is longer than this (`0` = always chunk) |
| `DETECT_CHUNK_THRESHOLD_TOKENS` | `200000` | Also chunk if the formatted transcript is estimated over this (`0` disables) |
| `CHUNK_DURATION_MINUTES` | `15` | Window size used only after the threshold is exceeded |
| `CHUNK_OVERLAP_MINUTES` | `1` | Overlap between those windows |
| `PODCLEAN_RUNS_DIR` | `~/.podclean/runs` | Artifact root |
| `PODCLEAN_RETENTION_DAYS` | `14` | Age after which run folders are deleted (negative disables pruning) |
| `PODCLEAN_METRICS_PATH` | `~/.podclean/metrics.jsonl` | Append-only metrics |
| `BUFFER_SECONDS` | `0` | Extra pad around each ad after the word edges |
| `SNAP_WINDOW_SECONDS` | `1` | Max move when snapping a cut to silence |
| `SNAP_SILENCE_DBFS` | `-40` | RMS level treated as a gap |
| `CROSSFADE_MS` | `80` | Crossfade at each splice |
| `FADE_IN_MS` / `FADE_OUT_MS` | `0` | Fades at the cleaned file's ends |

After `uv tool install` / `uv tool upgrade podclean`, copy any new keys from `.env.example` into `~/.config/podclean/.env`. Existing `GEMINI_API_KEY` and Whisper settings keep working; no flag changes are required for daily `podclean feed … --upload --cleanup` routines.

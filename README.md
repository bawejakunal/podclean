# 🎧 PodClean — Podcast Ad Remover

Automatically detect and remove spoken advertisements from podcast episodes using AI.

PodClean transcribes your podcast audio, uses an LLM (Google Gemini) to identify ad segments, and produces a clean audio file with smooth transitions — locally on **macOS** (Apple Silicon via MLX) or **Linux** (faster-whisper on CPU, or CUDA when available).

## How It Works

```
Audio File → Transcribe (Whisper) → Detect Ads (Gemini AI) → Remove & Export → Clean MP3 ✨
```

1. **Transcribe** — Uses [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on Apple Silicon or [faster-whisper](https://github.com/SYSTRAN/faster-whisper) elsewhere to generate a timestamped transcript with word-level precision
2. **Detect** — Sends the numbered transcript (each line has an ID plus start **and** end time) to Google Gemini in **one call** for a typical episode. The model returns line IDs, not free-form seconds. A follow-up verify call reviews those IDs, then one call per ad picks the first and last ad *word* (so a line that contains both the ad and the show is cut at the word, not the line). Invalid replies fall back to the line bounds. Very long episodes (over about 3 hours, or a large token estimate) split into overlapping windows as a fallback
3. **Remove** — Snaps each cut to the nearest quiet gap within about ±1s without entering a neighboring non-ad word, then joins the kept audio with a short crossfade (default 80 ms, no extra padding). Invalid regions (inverted, out of range, NaN) are dropped with a warning and never applied silently
4. **Export** — Outputs a clean MP3 file ready to listen to

Gemini's free tier allows 20 requests per day per model. With verify and word-edge calls on, a typical episode uses **three Gemini calls**: one detect, one verify, and one batched edge call that refines every ad at once (`EDGE_REFINE_MODE=per-region` restores one edge call per ad). Detect only splits into overlapping windows when the episode is longer than `DETECT_CHUNK_THRESHOLD_MINUTES` (default 3 hours) or the formatted transcript is estimated over `DETECT_CHUNK_THRESHOLD_TOKENS`.

| Episode | Ads | Detect + verify + edges (before → after) |
|---------|-----|------------------------------------------|
| 25 minutes | 3 | 1+1+3 = 5 → 1+1+1 = **3** |
| 2 hours | 6 | 1+1+6 = 8 → 1+1+1 = **3** |

A run prints `Gemini calls this episode: N (detect 1, verify 1, edges 1)`, adds retries and fallback attempts when there were any, and stores `gemini_calls` / `gemini_requests` in the run's `meta.json` and in `metrics.jsonl`. No ads found is one call; if verify rejects everything, two.

## Quick Start

### Prerequisites

- Python 3.11+
- ffmpeg
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg` (or your distro equivalent)
- A [Gemini API key](https://aistudio.google.com/apikey) (free tier works great)

### Installation

Install PodClean as a standalone command so `podclean` lands on your `PATH` (typically `~/.local/bin`). The package gets its own isolated environment; you do not need a project venv to run it.

```bash
# from a clone of this repo
uv tool install .
```

For development against a checkout (the installed command tracks your local edits):

```bash
uv tool install -e .
```

Upgrade or remove that install later:

```bash
uv tool upgrade podclean
uv tool uninstall podclean
```

`pipx` is the same idea if you prefer it:

```bash
pipx install .
pipx upgrade podclean
pipx uninstall podclean
```

If `podclean` is not found after install, `~/.local/bin` is probably not on `PATH`. Fix that with:

```bash
uv tool update-shell
# then restart the shell, or: source ~/.bashrc / ~/.zshrc
```

The install pulls the Whisper stack that matches this machine. You do **not** need both backends.

| Platform | Package installed automatically |
|----------|----------------------------------|
| macOS Apple Silicon (`darwin` + `arm64`) | `mlx-whisper` |
| Linux, Intel Mac, and other non-MLX hosts | `faster-whisper` (>= 1.1, the first release that knows `large-v3-turbo`) and `av>=11,<19` |

On the faster-whisper path, PyAV is capped below 19 because 1.2.1 still passes `metadata_errors` to `av.open()`, which PyAV 19 removed. Pinning `av` 18.x restores transcription. Drop the cap when a faster-whisper release includes the upstream fix.

To force a backend (in addition to, or instead of, the automatic extra):

```bash
# faster-whisper on any platform (Linux/CPU default; also useful on a Mac)
uv tool install ".[cpu]"

# mlx-whisper (Apple Silicon). Will not install usefully on Linux.
uv tool install ".[mlx]"
```

If you force the non-default extra, set `WHISPER_BACKEND` to match (see below).

### Configuration

PodClean reads process environment variables first, then layers `.env` files. The first file that defines a key wins; later files only fill keys that are still unset. Search order, highest priority first:

1. `PODCLEAN_ENV` — explicit path to a file, if set
2. `.env` in the current working directory
3. `$XDG_CONFIG_HOME/podclean/.env` (defaults to `~/.config/podclean/.env`)
4. `~/.podclean/.env`
5. A checkout-root `.env` when running from an editable/source install

A tool install does **not** keep reading `.env` from the git clone unless you run the command from that directory or copy the file to one of the paths above. After `uv tool install` / `pipx install`, put your API key in the user config file:

```bash
mkdir -p ~/.config/podclean
cp .env.example ~/.config/podclean/.env
# Edit ~/.config/podclean/.env and add your Gemini API key
```

A project-local `.env` in the directory you run `podclean` from still works and overrides matching keys in the user config file.

Leave `WHISPER_MODEL` unset unless you want to override the backend default. Model IDs are **not** interchangeable:

| Backend | Default model | Example `--model` / `WHISPER_MODEL` |
|---------|---------------|--------------------------------------|
| `mlx` | `mlx-community/whisper-large-v3-turbo` | HuggingFace repo id |
| `faster-whisper` | `large-v3-turbo` | Size/name (`tiny`, `small`, `large-v3`, `large-v3-turbo`) |

### Usage

#### Process a local audio file
```bash
podclean file episode.mp3
```

#### Process from an RSS feed (e.g., The Daily Stoic)
```bash
podclean feed "https://rss.art19.com/the-daily-stoic"
```

#### List episodes from a feed
```bash
podclean list "https://rss.art19.com/the-daily-stoic"
```

#### Process a specific episode (e.g., #3 from the feed)
```bash
podclean feed "https://rss.art19.com/the-daily-stoic" -n 3
```

#### Preview detected ads without processing
```bash
podclean file episode.mp3 --preview
```

#### Delete this run's local files after upload
`--cleanup` deletes **large audio** that the same `file` / `feed` run created:

- the downloaded episode audio (`feed`, unless it was already cached)
- the cleaned output audio, **only once it has been uploaded** with `--upload`; otherwise it is kept and PodClean says so

Transcripts in the per-run artifact folder under `~/.podclean/runs/` are **kept** so you can inspect what Gemini returned. Folders older than `PODCLEAN_RETENTION_DAYS` (default 14) are pruned at the start of the next run; a negative value disables pruning. Cache-dir audio and its sidecar transcript are still deleted after a full `feed` run so dynamic ad insertion cannot reuse a stale transcript.

Your input file, earlier runs' output, and anything on S3 are never touched.

```bash
podclean feed "https://rss.art19.com/the-daily-stoic" --upload --cleanup
podclean file episode.mp3 --upload --cleanup
```

Cleanup also runs if the command fails partway. If a file cannot be deleted, PodClean prints the count and exits with status 1 (unless the command already failed, in which case its own error is reported).

#### Use a different Whisper model
```bash
# faster-whisper (Linux / CPU)
podclean file episode.mp3 --model small
podclean file episode.mp3 --model large-v3

# mlx-whisper (Apple Silicon)
podclean file episode.mp3 --model mlx-community/whisper-large-v3-turbo
```

#### Use a different Gemini model
```bash
podclean file episode.mp3 --llm-model gemini-4-hydrogen
podclean file episode.mp3 --llm-model gemini-3.8-flash --llm-thinking-level high
```

## Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | Whisper model id for the **active** backend (HF repo on MLX; size/name on faster-whisper) | backend default |
| `--llm-model` | Gemini model id for detection and verify (or `LLM_MODEL`) | `gemini-4-hydrogen` |
| `--llm-fallback-model` | Gemini model to try after retries (429/503, timeout, disconnect) | `gemini-3.8-flash` |
| `--llm-thinking-level` | Thinking level. Hydrogen accepts `low`, `medium`, `high`, `xhigh` | `medium` |
| `--llm-temperature` | Sampling temperature (Gemini 2.5; omitted by default on Gemini 3 and 4) | unset |
| `--output` | Output file path | `./output/<name>_clean.mp3` |
| `--preview` | Show detected ads without processing | off |
| `--api-key` | Gemini API key (or set in .env) | — |
| `--cleanup` | Delete large audio this run created (download + uploaded output). Transcripts and run artifacts are kept | off |

## Configuration (`.env`)

See [Configuration](#configuration) above for where these files are read from (`~/.config/podclean/.env` after a tool install, or `.env` in the working directory).

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google Gemini API key | *(required)* |
| `LLM_MODEL` | Gemini model id for detection and verify | `gemini-4-hydrogen` |
| `LLM_RETRY_WAITS` | Seconds to wait before each retry of a 429/503, timeout, or dropped connection on a model, then fall back. `0` means no retries | `15,30,60` |
| `LLM_TIMEOUT_SECONDS` | Per-request HTTP timeout for Gemini. `0` disables (SDK waits forever) | `600` |
| `EDGE_REFINE_MODE` | `batch` (one call for all ads) or `per-region` (older, one call per ad) | `batch` |
| `LLM_FALLBACK_MODEL` | Fallback model after retries (429/503, timeout, disconnect) | `gemini-3.8-flash` |
| `LLM_THINKING_LEVEL` | Thinking level (`medium` on the default model) | `medium` |
| `LLM_TEMPERATURE` | Sampling temperature (optional; omitted on Gemini 3 and 4 unless set) | unset |
| `DETECT_CHUNK_THRESHOLD_MINUTES` | Detect sends the whole transcript until the episode is longer than this. `0` restores always-chunking | `180` |
| `DETECT_CHUNK_THRESHOLD_TOKENS` | Also chunk if the formatted transcript is estimated over this many tokens (`chars/4`). `0` disables the token gate | `200000` |
| `CHUNK_DURATION_MINUTES` | Window size when chunking *does* run | `15` |
| `CHUNK_OVERLAP_MINUTES` | Overlap between those windows | `1` |
| `PODCLEAN_RUNS_DIR` | Per-run artifact folder | `~/.podclean/runs` |
| `PODCLEAN_RETENTION_DAYS` | How long to keep run artifacts (negative disables pruning) | `14` |
| `PODCLEAN_METRICS_PATH` | Append-only JSONL of per-run metrics | `~/.podclean/metrics.jsonl` |
| `WHISPER_BACKEND` | `mlx` or `faster-whisper` | Darwin → `mlx`, else `faster-whisper` (or the installed backend) |
| `WHISPER_MODEL` | Whisper model id (format depends on backend) | `mlx-community/whisper-large-v3-turbo` or `large-v3-turbo` |
| `WHISPER_DEVICE` | Inference device | `gpu` (mlx) / `cpu` (faster-whisper; `cuda` when available) |
| `WHISPER_COMPUTE_TYPE` | faster-whisper compute type | `int8` |
| `OUTPUT_FORMAT` | Output format (mp3/wav/m4a) | `mp3` |
| `OUTPUT_BITRATE` | Output audio bitrate | `192k` |
| `BUFFER_SECONDS` | Extra pad before and after each ad (0 uses the word edges) | `0` |
| `SNAP_WINDOW_SECONDS` | How far a cut may move to reach silence | `1` |
| `SNAP_SILENCE_DBFS` | Level treated as silence when snapping | `-40` |
| `CROSSFADE_MS` | Crossfade duration between cuts | `80` |
| `FADE_IN_MS` | Fade at the start of the cleaned file | `0` |
| `FADE_OUT_MS` | Fade at the end of the cleaned file | `0` |

Runtime backend selection: `WHISPER_BACKEND` → whichever of `mlx-whisper` / `faster-whisper` is installed (platform default if both) → Darwin → mlx, otherwise faster-whisper. If the chosen backend is missing, the CLI errors with the exact `pip install` command to fix it.

Switching backends also switches the model and device defaults, so a machine configured for MLX can run faster-whisper (and vice versa) without hand-editing `WHISPER_MODEL`. Anything you set explicitly is always kept.

The default detection and verify model is **Gemini 4 Hydrogen** (`gemini-4-hydrogen`). Google recommends it for new projects. Checked on 3 Dec 2026 against [Google's models page](https://ai.google.dev/gemini-api/docs/models) and the [Hydrogen model page](https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen). It is a stable id, not a preview and not a `*-latest` alias. Gemini 4 has no Flash model.

The fallback after retries is `gemini-3.8-flash`, the newest stable Flash that is still served as itself. 429/503, request timeouts, and dropped connections (`RemoteProtocolError`, read/connect timeouts) use `LLM_RETRY_WAITS` then the fallback. Daily-quota 429s (free tier is 20 requests/day per model) skip further retries on that model and move to the fallback immediately, or fail with a clear error if both models are exhausted. Brief per-minute 429s still retry with backoff. Each Gemini HTTP request times out after `LLM_TIMEOUT_SECONDS` (default 600, ten minutes). PodClean sends JSON schema output and `thinking_level` (default `medium`, which Hydrogen accepts; `xhigh` is also valid there) and omits temperature unless you set `LLM_TEMPERATURE`. Hydrogen's own default thinking level is `high`; PodClean still sends `medium` unless you override it. `minimal` is not valid on Hydrogen or on 3.8 Flash; PodClean moves it to `low`. On the 3.8 fallback, `xhigh` is moved to `high`.

`gemini-2.5-flash` auto-routes to `gemini-3.5-flash-lite`. `gemini-3.5-flash` auto-routes to `gemini-3.6-flash`. `gemini-3.7-flash` auto-routes to `gemini-3.8-flash`. Do not pin those routed ids.

`gemini-2.5-flash` is deprecated and auto-routes to `gemini-3.5-flash-lite`. That routing is the confirmed explanation for the Dec 1 detection speedup. Do not pin it.

## Run artifacts

Every `file` / `feed` run writes a folder under `~/.podclean/runs/<timestamp>_<slug>/` (see [docs/run-artifacts.md](docs/run-artifacts.md)):

- `transcript.json` — Whisper output with word timestamps
- `llm/` — raw request, raw response, model name, `model_version`, token usage
- `stages/` — regions after each pipeline stage (detect or chunk-N, merge, verify, filter, word-edges, final)
- `decisions.jsonl` — keep / repair / drop decisions
- `metrics.json` — copied as one line onto `~/.podclean/metrics.jsonl`

`--cleanup` does not delete this folder. Set `PODCLEAN_RETENTION_DAYS` to a negative value to disable pruning (not recommended). `0` still prunes completed runs older than the one-hour in-progress grace period.

The investigation behind the ID-based protocol is in [docs/boundary-quality-plan.md](docs/boundary-quality-plan.md).

## Performance

Typical processing times for a 1-hour episode:

| Platform | Whisper Model | Time | Accuracy |
|----------|---------------|------|----------|
| Apple Silicon (MLX GPU) | `mlx-community/whisper-large-v3-turbo` | ~3–8 min | Best |
| Linux CPU (faster-whisper, `int8`) | `large-v3-turbo` | longer; hardware-dependent | Best |
| Either backend | `small` | faster | Good |

CUDA is optional. Linux works on CPU with the default `WHISPER_DEVICE=cpu` / `WHISPER_COMPUTE_TYPE=int8`.

## Development

For contributors who want a project virtualenv instead of `uv tool install -e .`:

```bash
cd ~/podclean
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Force a backend extra the same way: `pip install -e ".[cpu]"` or `pip install -e ".[mlx]"`. If you force the non-default extra, set `WHISPER_BACKEND` to match.

A local `.env` in the checkout root is picked up automatically (see Configuration above). Copy `.env.example` to `.env` and add your Gemini API key.

Run the test suite from the checkout:

```bash
python -m unittest discover -s tests
```

## Project Structure

```
podclean/
├── pyproject.toml          # Project config & dependencies
├── AGENTS.md               # Invariants for coding agents
├── .env.example            # Template for ~/.config/podclean/.env or ./.env
├── .env                    # Local API key (not committed; optional)
├── podclean/
│   ├── cli.py              # CLI entry point
│   ├── config.py           # Configuration management
│   ├── fetcher.py          # RSS feed parsing & audio download
│   ├── transcriber.py      # Whisper audio transcription
│   ├── whisper_backend.py  # mlx vs faster-whisper selection
│   ├── detector.py         # Gemini-based ad detection (ID protocol)
│   ├── gemini.py           # Model config, JSON schema, retries, fallback
│   ├── processor.py        # Audio cutting & reassembly
│   ├── regions.py          # Region validation / repair
│   ├── runlog.py           # Per-run artifacts and retention
│   └── models.py           # Data models
├── docs/                   # Run artifacts + boundary-quality plan
└── output/                 # Cleaned audio files
```

## License

MIT

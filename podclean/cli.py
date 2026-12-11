"""CLI entry point for PodClean — podcast ad removal tool."""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from podclean.cleanup import CleanupSummary, RunArtifacts, remove_files
from podclean.config import Config, get_config
from podclean.detector import AdDetector
from podclean.fetcher import PodcastFetcher
from podclean.models import AdRegion, ProcessingResult, TranscriptSegment
from podclean.notifier import send_notification
from podclean.processor import AudioProcessor
from podclean.runlog import RunLog, prune_run_dirs, utc_now
from podclean.transcriber import Transcriber
from podclean.uploader import upload_to_s3

console = Console()

WHISPER_MODEL_HELP = (
    "Whisper model ID. MLX uses a HuggingFace repo "
    "(e.g. mlx-community/whisper-large-v3-turbo); "
    "faster-whisper uses a size/name (e.g. large-v3-turbo). "
    "Defaults follow the active backend; WHISPER_MODEL overrides."
)

CLEANUP_HELP = (
    "Delete large audio this run created (the download, and the cleaned "
    "output once uploaded). Transcripts and ~/.podclean/runs artifacts are kept."
)

LLM_MODEL_HELP = (
    "Gemini model id for ad detection and verify (or set LLM_MODEL). "
    "Default: gemini-4-hydrogen."
)


def _print_banner() -> None:
    """Print the PodClean ASCII banner."""
    banner = Text()
    banner.append("🎧 ", style="bold")
    banner.append("Pod", style="bold cyan")
    banner.append("Clean", style="bold green")
    banner.append(" — Podcast Ad Remover", style="dim")
    console.print(Panel(banner, border_style="dim cyan", padding=(0, 2)))


def _print_ad_table(ad_regions: list[AdRegion]) -> None:
    """Print a rich table of detected ad regions."""
    table = Table(
        title="🔍 Detected Ad Segments",
        title_style="bold yellow",
        border_style="dim",
        show_lines=True,
    )
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Start", style="cyan", width=8)
    table.add_column("End", style="cyan", width=8)
    table.add_column("Duration", style="magenta", width=10)
    table.add_column("Confidence", width=12, justify="center")
    table.add_column("Reason", style="white", max_width=40)

    for i, ad in enumerate(ad_regions, 1):
        # Format timestamps as MM:SS
        start_m, start_s = divmod(int(ad.start), 60)
        end_m, end_s = divmod(int(ad.end), 60)
        dur = ad.duration

        # Color confidence
        if ad.confidence >= 0.8:
            conf_style = "bold green"
        elif ad.confidence >= 0.6:
            conf_style = "yellow"
        else:
            conf_style = "red"

        table.add_row(
            str(i),
            f"{start_m:02d}:{start_s:02d}",
            f"{end_m:02d}:{end_s:02d}",
            f"{dur:.0f}s",
            Text(f"{ad.confidence:.0%}", style=conf_style),
            ad.reason[:40],
        )

    console.print(table)


def _print_result(result: ProcessingResult) -> None:
    """Print processing results."""
    console.print()
    console.print(
        Panel(
            result.summary(),
            title="✅ Processing Complete",
            title_align="left",
            border_style="green",
            padding=(1, 2),
        )
    )


def _run_pipeline(
    audio_path: Path,
    output: str | None,
    model: str | None,
    preview: bool,
    config: Config,
    artifacts: RunArtifacts | None = None,
    run_log: RunLog | None = None,
    episode_title: str | None = None,
) -> ProcessingResult | None:
    """Run the full ad detection and removal pipeline.

    Files this run creates are recorded in *artifacts* when it is given.
    Transcripts are copied into *run_log* and are not deleted by ``--cleanup``.
    """
    cache_path = audio_path.with_suffix(".json")
    t_transcribe = 0.0
    t_detect = 0.0
    result: ProcessingResult | None = None

    try:
        # --- Step 1: Transcribe ---
        console.print()
        console.print("[bold cyan]Step 1/3:[/] Transcribing audio...", highlight=False)
        console.print(
            f"  Backend: [yellow]{config.whisper_backend}[/]  "
            f"Model: [yellow]{config.whisper_model}[/]  "
            f"File: [dim]{audio_path.name}[/]"
        )
        console.print()

        t0 = time.time()

        if cache_path.exists():
            console.print(
                f"  [green]✓[/green] Found cached transcript: [dim]{cache_path.name}[/dim]"
            )
            with open(cache_path, encoding="utf-8") as f:
                data = json.load(f)
                segments = [TranscriptSegment.from_dict(d) for d in data]
        else:
            transcriber = Transcriber(model_size=model)
            segments = transcriber.transcribe(audio_path)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump([s.to_dict() for s in segments], f)

        t_transcribe = time.time() - t0
        if run_log is not None:
            run_log.save_transcript(segments)

        total_words = sum(len(s.words) for s in segments)
        console.print(
            f"  ✓ Transcribed [green]{len(segments)}[/] segments, "
            f"[green]{total_words:,}[/] words "
            f"in [cyan]{t_transcribe:.1f}s[/]"
        )

        # --- Step 2: Detect Ads ---
        console.print()
        console.print(
            "[bold cyan]Step 2/3:[/] Detecting advertisements...", highlight=False
        )
        console.print()

        t0 = time.time()
        detector = AdDetector(config=config, run_log=run_log)
        ad_regions = detector.detect_ads(segments)
        t_detect = time.time() - t0

        console.print(
            f"  ✓ Found [yellow]{len(ad_regions)}[/] ad segments "
            f"in [cyan]{t_detect:.1f}s[/]"
        )

        _write_run_metrics(
            config,
            run_log,
            audio_path=audio_path,
            episode_title=episode_title,
            segments=segments,
            ad_regions=ad_regions,
            t_transcribe=t_transcribe,
            t_detect=t_detect,
            preview=preview,
        )

        if not ad_regions:
            console.print()
            console.print("[green]No ads detected![/] Your episode is clean. 🎉")
            if not preview:
                _cleanup_cache(audio_path, cache_path, config.cache_dir)
            return None

        _print_ad_table(ad_regions)

        # --- Step 3: Process Audio ---
        console.print()
        processor = AudioProcessor()

        if preview:
            console.print(
                "[bold cyan]Step 3/3:[/] Preview mode (no audio changes)",
                highlight=False,
            )
            result = processor.preview(audio_path, ad_regions)
        else:
            console.print(
                "[bold cyan]Step 3/3:[/] Removing ads and generating clean audio...",
                highlight=False,
            )
            console.print()

            output_path = Path(output) if output else None
            t0 = time.time()
            result = processor.process(audio_path, ad_regions, output_path=output_path)
            if artifacts is not None:
                artifacts.output = Path(result.output_path)
            t_process = time.time() - t0
            console.print(f"  ✓ Audio processed in [cyan]{t_process:.1f}s[/]")

        _print_result(result)
        if run_log is not None and result is not None:
            run_log.update_meta(
                output_path=result.output_path,
                original_duration=result.original_duration,
                cleaned_duration=result.cleaned_duration,
                ads_removed=result.ads_removed,
            )

    except Exception:
        _cleanup_cache(audio_path, cache_path, config.cache_dir)
        raise

    if not preview:
        _cleanup_cache(audio_path, cache_path, config.cache_dir)

    return result


def _write_run_metrics(
    config: Config,
    run_log: RunLog | None,
    *,
    audio_path: Path,
    episode_title: str | None,
    segments: list[TranscriptSegment],
    ad_regions: list[AdRegion],
    t_transcribe: float,
    t_detect: float,
    preview: bool,
) -> None:
    if run_log is None:
        return
    invalid = 0
    for region in ad_regions:
        if region.duration <= 0:
            invalid += 1
    record = {
        "ts": utc_now().isoformat(),
        "run_id": run_log.directory.name,
        "episode_title": episode_title or audio_path.stem,
        "audio_path": str(audio_path),
        "model": config.llm_model,
        "fallback_model": config.llm_fallback_model,
        "thinking_level": config.llm_thinking_level,
        "temperature": config.llm_temperature,
        "model_version": run_log.meta.get("last_model_version"),
        "whisper_backend": config.whisper_backend,
        "whisper_model": config.whisper_model,
        "segment_count": len(segments),
        "region_count": len(ad_regions),
        "invalid_count": invalid,
        "ad_seconds": round(sum(r.duration for r in ad_regions), 3),
        "regions": [r.to_dict() for r in ad_regions],
        "transcribe_s": round(t_transcribe, 3),
        "detect_s": round(t_detect, 3),
        "tokens": run_log.meta.get("last_usage") or {},
        "gemini_calls": run_log.meta.get("gemini_calls"),
        "gemini_requests": run_log.meta.get("gemini_requests"),
        "gemini_calls_by_name": run_log.meta.get("gemini_calls_by_name"),
        "preview": preview,
    }
    run_log.append_metrics(config.metrics_path, record)


def _cleanup_cache(audio_path: Path, cache_path: Path, cache_dir: Path) -> None:
    """Delete cached audio and its sidecar transcript after a run.

    Dynamic ad insertion can change the file at the same enclosure URL, so
    the cache sidecar must not outlive the audio.  The run-artifact folder
    keeps an archival copy of the transcript.  Sidecars next to a local
    ``file`` input (outside the cache dir) are left in place.
    """
    if cache_path.exists() and cache_path.parent.resolve() == cache_dir.resolve():
        try:
            cache_path.unlink()
        except OSError:
            pass
    if audio_path.exists() and audio_path.parent.resolve() == cache_dir.resolve():
        try:
            audio_path.unlink()
        except OSError:
            pass


def _start_run_log(config: Config, slug: str) -> RunLog:
    prune_run_dirs(config.runs_dir, config.retention_days)
    log = RunLog.create(config.runs_dir, slug)
    log.update_meta(
        llm_model=config.llm_model,
        llm_fallback_model=config.llm_fallback_model,
        llm_thinking_level=config.llm_thinking_level,
        whisper_backend=config.whisper_backend,
        whisper_model=config.whisper_model,
    )
    return log


def _llm_overrides(
    llm_model: str | None,
    llm_fallback_model: str | None,
    llm_temperature: float | None,
    llm_thinking_level: str | None,
) -> dict:
    overrides: dict = {}
    if llm_model:
        overrides["llm_model"] = llm_model
    if llm_fallback_model is not None:
        overrides["llm_fallback_model"] = llm_fallback_model
    if llm_temperature is not None:
        overrides["llm_temperature"] = llm_temperature
    if llm_thinking_level:
        overrides["llm_thinking_level"] = llm_thinking_level
    return overrides


def _run_cleanup(artifacts: RunArtifacts) -> CleanupSummary:
    """Delete the files this run created and print a short summary."""
    summary = remove_files(artifacts.removable())
    _print_cleanup_summary(summary, artifacts)
    return summary


@contextmanager
def _cleanup_after(enabled: bool, artifacts: RunArtifacts) -> Iterator[None]:
    """Delete this run's files once the wrapped command finishes, even on failure.

    A failed deletion exits nonzero only when the command itself succeeded, so
    it never masks the command's own error or exit status.
    """
    if not enabled:
        yield
        return
    try:
        yield
    except BaseException:
        _run_cleanup(artifacts)
        raise
    if _run_cleanup(artifacts).errors:
        sys.exit(1)


def _print_cleanup_summary(summary: CleanupSummary, artifacts: RunArtifacts) -> None:
    """Print counts and approximate bytes freed."""
    console.print()
    console.print("[bold cyan]Cleanup[/]")
    if summary.files_removed:
        console.print(
            f"  [green]✓[/] Removed [green]{summary.files_removed}[/] file(s) "
            f"created by this run, freed [cyan]{summary.format_bytes()}[/]"
        )
    else:
        console.print("  Nothing to clean (0 files, 0 bytes).")
    if artifacts.kept_output is not None:
        console.print(
            f"  Kept [dim]{artifacts.kept_output}[/]: it was not uploaded to S3."
        )
    if summary.errors:
        console.print(f"  [red]✗[/] Could not delete {summary.errors} file(s).")


@click.group()
@click.version_option(version="0.1.0", prog_name="podclean")
def cli() -> None:
    """🎧 PodClean — Automatically remove spoken ads from podcast episodes."""
    pass


@cli.command()
@click.argument("audio_file", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", type=str, default=None, help="Output file path")
@click.option(
    "-m",
    "--model",
    type=str,
    default=None,
    help=WHISPER_MODEL_HELP,
)
@click.option(
    "--preview", is_flag=True, help="Preview detected ads without processing audio"
)
@click.option(
    "--api-key", type=str, default=None, help="Gemini API key (or set GEMINI_API_KEY)"
)
@click.option(
    "--llm-model",
    type=str,
    default=None,
    help=LLM_MODEL_HELP,
)
@click.option(
    "--llm-fallback-model",
    type=str,
    default=None,
    help="Gemini model after retries (429/503, timeout, disconnect; or LLM_FALLBACK_MODEL). Default: gemini-3.8-flash.",
)
@click.option(
    "--llm-temperature",
    type=float,
    default=None,
    help="Sampling temperature (Gemini 2.5; omitted by default on Gemini 3 and 4)",
)
@click.option(
    "--llm-thinking-level",
    type=str,
    default=None,
    help=(
        "Thinking level (or LLM_THINKING_LEVEL). Default medium. "
        "gemini-4-hydrogen: low, medium, high, xhigh. "
        "Fallback gemini-3.8-flash accepts low, medium, high."
    ),
)
@click.option("--upload", is_flag=True, help="Upload cleaned audio to AWS S3")
@click.option("--notify", is_flag=True, help="Send email notification with the download link")
@click.option("--cleanup", is_flag=True, help=CLEANUP_HELP)
def file(
    audio_file: Path,
    output: str | None,
    model: str | None,
    preview: bool,
    api_key: str | None,
    llm_model: str | None,
    llm_fallback_model: str | None,
    llm_temperature: float | None,
    llm_thinking_level: str | None,
    upload: bool,
    notify: bool,
    cleanup: bool,
) -> None:
    """Process a local audio file to remove ads.

    Example: podclean file episode.mp3
    """
    _print_banner()

    # Build config with overrides
    overrides: dict = {}
    if api_key:
        overrides["gemini_api_key"] = api_key
    if model:
        overrides["whisper_model"] = model
    overrides.update(
        _llm_overrides(
            llm_model, llm_fallback_model, llm_temperature, llm_thinking_level
        )
    )
    config = get_config(**overrides)

    # Validate config
    errors = config.validate()
    if errors:
        for err in errors:
            console.print(f"[red]✗ Config error:[/] {err}")
        sys.exit(1)

    console.print(f"Processing: [bold]{audio_file.name}[/]")
    artifacts = RunArtifacts()
    run_log = _start_run_log(config, audio_file.stem)
    with _cleanup_after(cleanup, artifacts):
        result = _run_pipeline(
            audio_file,
            output,
            model,
            preview,
            config,
            artifacts,
            run_log=run_log,
            episode_title=audio_file.stem,
        )

        if result and not preview:
            rss_url = None
            file_url = None
            if upload or notify:
                rss_url, file_url = upload_to_s3(
                    Path(result.output_path),
                    episode_title=audio_file.stem,
                    duration_seconds=result.cleaned_duration,
                )
                artifacts.uploaded = bool(file_url)
                if rss_url and file_url:
                    console.print(f"[green]✓ RSS Feed:[/] {rss_url}")
                    console.print(f"[green]✓ Audio URL:[/] {file_url}")

            if notify:
                if rss_url and file_url:
                    success = send_notification(
                        subject="PodClean: Your audio is ready!",
                        body=f"Your cleaned podcast episode is ready.\n\nRSS Feed URL (for YouTube Music): {rss_url}\nDirect Audio File: {file_url}"
                    )
                    if success:
                        console.print("[green]✓ Notification sent successfully![/]")
                    else:
                        console.print("[red]✗ Failed to send notification.[/]")
                else:
                    console.print("[yellow]⚠ Cannot send notification because the upload failed or was not requested.[/]")


@cli.command()
@click.argument("rss_url", type=str)
@click.option("-o", "--output", type=str, default=None, help="Output file path")
@click.option(
    "-m",
    "--model",
    type=str,
    default=None,
    help=WHISPER_MODEL_HELP,
)
@click.option(
    "-n",
    "--episode-num",
    type=int,
    default=1,
    help="Episode number to process (1 = latest, default: 1)",
)
@click.option(
    "--preview", is_flag=True, help="Preview detected ads without processing audio"
)
@click.option(
    "--api-key", type=str, default=None, help="Gemini API key (or set GEMINI_API_KEY)"
)
@click.option(
    "--llm-model",
    type=str,
    default=None,
    help=LLM_MODEL_HELP,
)
@click.option(
    "--llm-fallback-model",
    type=str,
    default=None,
    help="Gemini model after retries (429/503, timeout, disconnect; or LLM_FALLBACK_MODEL). Default: gemini-3.8-flash.",
)
@click.option(
    "--llm-temperature",
    type=float,
    default=None,
    help="Sampling temperature (Gemini 2.5; omitted by default on Gemini 3 and 4)",
)
@click.option(
    "--llm-thinking-level",
    type=str,
    default=None,
    help=(
        "Thinking level (or LLM_THINKING_LEVEL). Default medium. "
        "gemini-4-hydrogen: low, medium, high, xhigh. "
        "Fallback gemini-3.8-flash accepts low, medium, high."
    ),
)
@click.option("--upload", is_flag=True, help="Upload cleaned audio to AWS S3")
@click.option("--notify", is_flag=True, help="Send email notification with the download link")
@click.option("--cleanup", is_flag=True, help=CLEANUP_HELP)
def feed(
    rss_url: str,
    output: str | None,
    model: str | None,
    episode_num: int,
    preview: bool,
    api_key: str | None,
    llm_model: str | None,
    llm_fallback_model: str | None,
    llm_temperature: float | None,
    llm_thinking_level: str | None,
    upload: bool,
    notify: bool,
    cleanup: bool,
) -> None:
    """Process a podcast episode from an RSS feed.

    Example: podclean feed "https://rss.art19.com/the-daily-stoic"
    """
    _print_banner()

    # Build config with overrides
    overrides: dict = {}
    if api_key:
        overrides["gemini_api_key"] = api_key
    if model:
        overrides["whisper_model"] = model
    overrides.update(
        _llm_overrides(
            llm_model, llm_fallback_model, llm_temperature, llm_thinking_level
        )
    )
    config = get_config(**overrides)

    # Validate config
    errors = config.validate()
    if errors:
        for err in errors:
            console.print(f"[red]✗ Config error:[/] {err}")
        sys.exit(1)

    # Fetch episode
    fetcher = PodcastFetcher()
    console.print(f"Fetching feed: [dim]{rss_url}[/]")

    episodes = fetcher.list_episodes(rss_url)
    if not episodes:
        console.print("[red]✗ No episodes found in feed.[/]")
        sys.exit(1)

    if episode_num < 1 or episode_num > len(episodes):
        console.print(
            f"[red]✗ Episode #{episode_num} not found. Feed has {len(episodes)} episodes.[/]"
        )
        sys.exit(1)

    episode = episodes[episode_num - 1]
    console.print(f"Episode: [bold]{episode.title}[/]")
    console.print(f"Published: [dim]{episode.published}[/]")

    artifacts = RunArtifacts()
    run_log = _start_run_log(config, episode.title)
    with _cleanup_after(cleanup, artifacts):
        already_cached = fetcher.find_cached(episode) is not None
        audio_path = fetcher.download_episode(episode)
        if not already_cached:
            artifacts.add_scratch(audio_path)
            # Pair the cache sidecar with the download so --cleanup cannot
            # leave a stale transcript next to a deleted DAI file.
            artifacts.add_scratch(audio_path.with_suffix(".json"))
        console.print(f"Downloaded to: [dim]{audio_path}[/]")

        if output is None:
            # Remove invalid filename characters and spaces
            safe_title = re.sub(r"[^\w\s-]", "", episode.title).strip().replace(" ", "_")
            output = str(config.output_dir / f"{safe_title}_clean.{config.output_format}")

        result = _run_pipeline(
            audio_path,
            output,
            model,
            preview,
            config,
            artifacts,
            run_log=run_log,
            episode_title=episode.title,
        )

        if result and not preview:
            rss_url = None
            file_url = None
            if upload or notify:
                rss_url, file_url = upload_to_s3(
                    Path(result.output_path),
                    episode_title=episode.title,
                    duration_seconds=result.cleaned_duration,
                )
                artifacts.uploaded = bool(file_url)
                if rss_url and file_url:
                    console.print(f"[green]✓ RSS Feed:[/] {rss_url}")
                    console.print(f"[green]✓ Audio URL:[/] {file_url}")

            if notify:
                if rss_url and file_url:
                    success = send_notification(
                        subject=f"PodClean: {episode.title} is ready!",
                        body=f"Your cleaned podcast episode '{episode.title}' is ready.\n\nRSS Feed URL (for YouTube Music): {rss_url}\nDirect Audio File: {file_url}"
                    )
                    if success:
                        console.print("[green]✓ Notification sent successfully![/]")
                    else:
                        console.print("[red]✗ Failed to send notification.[/]")
                else:
                    console.print("[yellow]⚠ Cannot send notification because the upload failed or was not requested.[/]")



@cli.command(name="list")
@click.argument("rss_url", type=str)
@click.option("-n", "--limit", type=int, default=20, help="Number of episodes to show")
def list_episodes(rss_url: str, limit: int) -> None:
    """List recent episodes from an RSS feed.

    Example: podclean list "https://rss.art19.com/the-daily-stoic"
    """
    _print_banner()

    fetcher = PodcastFetcher()
    console.print(f"Fetching feed: [dim]{rss_url}[/]")

    episodes = fetcher.list_episodes(rss_url, limit=limit)
    if not episodes:
        console.print("[red]✗ No episodes found in feed.[/]")
        sys.exit(1)

    table = Table(
        title="📻 Episodes",
        title_style="bold cyan",
        border_style="dim",
    )
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Title", style="white", max_width=60)
    table.add_column("Published", style="cyan", width=14)
    table.add_column("Duration", style="magenta", width=10)

    for i, ep in enumerate(episodes, 1):
        table.add_row(str(i), ep.title, ep.published, ep.duration)

    console.print(table)
    console.print()
    console.print(
        "[dim]Use[/] [cyan]podclean feed <url> -n <number>[/] "
        "[dim]to process a specific episode[/]"
    )


if __name__ == "__main__":
    cli()

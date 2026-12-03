"""Per-run artifact folders, metrics lines, and retention pruning."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from podclean.models import AdRegion, TranscriptSegment
from podclean.regions import RegionDecision

console = Console()

_UNSAFE = re.compile(r"[^\w.-]+")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def slugify(text: str, max_len: int = 48) -> str:
    slug = _UNSAFE.sub("_", text.strip()).strip("._")
    return slug[:max_len] or "run"


def new_run_id(slug: str = "") -> str:
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    safe = slugify(slug) if slug else ""
    return f"{stamp}_{safe}" if safe else stamp


class RunLog:
    """Write detection artifacts under ``~/.podclean/runs/<id>/``.

    Transcripts, raw LLM payloads, and per-stage region lists live here and
    are **not** eligible for ``--cleanup``.  Old run directories are pruned
    by :func:`prune_run_dirs`.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "llm").mkdir(exist_ok=True)
        (self.directory / "stages").mkdir(exist_ok=True)
        self._decisions_path = self.directory / "decisions.jsonl"
        self.meta: dict[str, Any] = {
            "run_id": self.directory.name,
            "created_at": utc_now().isoformat(),
        }
        self._flush_meta()

    @classmethod
    def create(cls, runs_dir: Path, slug: str = "") -> RunLog:
        runs_dir = Path(runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_id = new_run_id(slug)
        path = runs_dir / run_id
        suffix = 1
        while True:
            try:
                path.mkdir()
                break
            except FileExistsError:
                path = runs_dir / f"{run_id}_{suffix}"
                suffix += 1
        log = cls(path)
        console.print(f"  Run artifacts: [dim]{path}[/]")
        return log

    def update_meta(self, **fields: Any) -> None:
        self.meta.update(fields)
        self._flush_meta()

    def _flush_meta(self) -> None:
        _write_json(self.directory / "meta.json", self.meta)

    def save_transcript(self, segments: list[TranscriptSegment]) -> Path:
        path = self.directory / "transcript.json"
        _write_json(path, [s.to_dict() for s in segments])
        return path

    def save_stage(self, name: str, regions: list[AdRegion]) -> Path:
        path = self.directory / "stages" / f"{name}.json"
        _write_json(path, [r.to_dict() for r in regions])
        return path

    def log_llm_call(
        self,
        name: str,
        *,
        model: str,
        prompt: str,
        response_text: str,
        response_schema: dict | None = None,
        model_version: str | None = None,
        usage: dict | None = None,
        used_fallback: bool = False,
        extra: dict | None = None,
    ) -> None:
        llm_dir = self.directory / "llm"
        (llm_dir / f"{name}-request.txt").write_text(prompt, encoding="utf-8")
        (llm_dir / f"{name}-response.txt").write_text(response_text, encoding="utf-8")
        meta = {
            "name": name,
            "model": model,
            "model_version": model_version,
            "used_fallback": used_fallback,
            "usage": usage or {},
            "response_schema": response_schema,
            "prompt_chars": len(prompt),
            "response_chars": len(response_text),
            "recorded_at": utc_now().isoformat(),
        }
        if extra:
            meta.update(extra)
        _write_json(llm_dir / f"{name}-meta.json", meta)

    def log_decisions(self, decisions: list[RegionDecision]) -> None:
        if not decisions:
            return
        with self._decisions_path.open("a", encoding="utf-8") as fh:
            for decision in decisions:
                fh.write(json.dumps(decision.to_dict(), default=str) + "\n")

    def append_metrics(self, metrics_path: Path, record: dict[str, Any]) -> None:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=str)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        _write_json(self.directory / "metrics.json", record)


# In-progress runs are skipped even when retention is 0, so a second
# invocation cannot delete another process's artifact folder mid-write.
_PRUNE_GRACE = timedelta(hours=1)


def prune_run_dirs(
    runs_dir: Path,
    retention_days: int,
    *,
    now: datetime | None = None,
) -> int:
    """Delete run directories older than *retention_days*.

    A negative *retention_days* disables pruning.  Directories touched within
    the last hour are left alone so an in-progress run is not removed.
    Missing entries (another process already pruned them) are skipped.
    """
    runs_dir = Path(runs_dir)
    if retention_days < 0 or not runs_dir.is_dir():
        return 0
    now = now or utc_now()
    cutoff = now - timedelta(days=retention_days)
    grace_cutoff = now - _PRUNE_GRACE
    removed = 0
    for child in runs_dir.iterdir():
        try:
            if not child.is_dir():
                continue
            mtime = datetime.fromtimestamp(child.stat().st_mtime, tz=timezone.utc)
        except FileNotFoundError:
            continue
        if mtime >= grace_cutoff:
            continue
        if mtime < cutoff:
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    if removed:
        console.print(
            f"  Pruned [cyan]{removed}[/] run folder(s) older than "
            f"{retention_days} day(s)"
        )
    return removed


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")

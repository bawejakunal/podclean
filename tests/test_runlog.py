"""Tests for per-run artifacts and retention pruning."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from podclean.models import AdRegion, TranscriptSegment
from podclean.regions import sanitize_regions
from podclean.runlog import RunLog, prune_run_dirs


class RunLogTest(TestCase):
    def test_writes_transcript_llm_and_stage_files(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            log = RunLog.create(root, "episode-one")
            log.save_transcript(
                [TranscriptSegment(start=0, end=1, text="hello")]
            )
            log.save_stage(
                "merged",
                [AdRegion(start=1, end=20, confidence=0.9, reason="ad")],
            )
            log.log_llm_call(
                "chunk-1",
                model="gemini-3.5-flash",
                prompt="PROMPT",
                response_text='{"ads":[]}',
                model_version="gemini-3.6-flash",
                usage={"prompt_token_count": 12},
            )
            kept, decisions = sanitize_regions(
                [AdRegion(start=90, end=10, confidence=0.5, reason="bad")],
                50.0,
                min_seconds=None,
                max_seconds=None,
                warn=False,
            )
            log.log_decisions(decisions)
            self.assertEqual(kept, [])
            self.assertTrue((log.directory / "transcript.json").is_file())
            self.assertTrue((log.directory / "stages" / "merged.json").is_file())
            self.assertTrue((log.directory / "llm" / "chunk-1-request.txt").is_file())
            self.assertTrue((log.directory / "llm" / "chunk-1-response.txt").is_file())
            meta = (log.directory / "llm" / "chunk-1-meta.json").read_text()
            self.assertIn("gemini-3.5-flash", meta)
            self.assertIn("gemini-3.6-flash", meta)
            self.assertTrue((log.directory / "decisions.jsonl").is_file())

    def test_prune_removes_old_run_dirs_only(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            old = root / "oldrun"
            new = root / "newrun"
            old.mkdir()
            new.mkdir()
            now = datetime(2026, 12, 3, tzinfo=timezone.utc)
            old_mtime = (now - timedelta(days=20)).timestamp()
            new_mtime = (now - timedelta(days=2)).timestamp()
            os_utime = __import__("os").utime
            os_utime(old, (old_mtime, old_mtime))
            os_utime(new, (new_mtime, new_mtime))
            removed = prune_run_dirs(root, 14, now=now)
            self.assertEqual(removed, 1)
            self.assertFalse(old.exists())
            self.assertTrue(new.exists())

    def test_create_reserves_unique_directory_on_collision(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            from unittest.mock import patch

            with patch("podclean.runlog.new_run_id", return_value="same"):
                first = RunLog.create(root, "ep")
                second = RunLog.create(root, "ep")
            self.assertNotEqual(first.directory, second.directory)
            self.assertTrue(first.directory.is_dir())
            self.assertTrue(second.directory.is_dir())

    def test_prune_skips_recent_dirs_even_when_retention_is_zero(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            active = root / "active"
            active.mkdir()
            now = datetime(2026, 12, 3, tzinfo=timezone.utc)
            __import__("os").utime(active, (now.timestamp(), now.timestamp()))
            removed = prune_run_dirs(root, 0, now=now)
            self.assertEqual(removed, 0)
            self.assertTrue(active.exists())

    def test_prune_skips_dirs_that_disappear(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            gone = root / "gone"
            gone.mkdir()
            now = datetime(2026, 12, 3, tzinfo=timezone.utc)
            old = (now - timedelta(days=20)).timestamp()
            __import__("os").utime(gone, (old, old))
            real_is_dir = Path.is_dir
            real_stat = Path.stat

            def is_dir(self: Path) -> bool:
                if self == gone:
                    return True
                return real_is_dir(self)

            def stat(self: Path, *args: object, **kwargs: object):
                if self == gone:
                    raise FileNotFoundError
                return real_stat(self, *args, **kwargs)

            from unittest.mock import patch

            with patch.object(Path, "is_dir", is_dir), patch.object(Path, "stat", stat):
                removed = prune_run_dirs(root, 14, now=now)
            self.assertEqual(removed, 0)

"""Tests for .env discovery used by tool installs and checkouts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest import TestCase

from podclean.config import (
    DEFAULT_CHUNK_DURATION_MINUTES,
    DEFAULT_CHUNK_OVERLAP_MINUTES,
    DEFAULT_DETECT_CHUNK_THRESHOLD_MINUTES,
    DEFAULT_DETECT_CHUNK_THRESHOLD_TOKENS,
    PODCLEAN_ENV_VAR,
    Config,
    dotenv_search_paths,
    is_source_checkout,
    load_dotenv_files,
)
from podclean.gemini import (
    DEFAULT_LLM_FALLBACK_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT_SECONDS,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class SourceCheckoutDetectionTest(TestCase):
    def test_checkout_with_pyproject_and_package(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write(root / "pyproject.toml", '[project]\nname = "podclean"\n')
            _write(root / "podclean" / "__init__.py", "")
            self.assertTrue(is_source_checkout(root))

    def test_site_packages_layout_is_not_a_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            site = Path(raw) / "lib" / "python3.12" / "site-packages"
            _write(site / "podclean" / "__init__.py", "")
            _write(site / ".env", "GEMINI_API_KEY=from-site-packages\n")
            self.assertFalse(is_source_checkout(site))


class DotenvSearchPathsTest(TestCase):
    def test_priority_order_and_xdg(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            cwd = tmp / "cwd"
            home = tmp / "home"
            xdg = tmp / "xdg"
            cwd.mkdir()
            home.mkdir()
            xdg.mkdir()

            paths = dotenv_search_paths(
                cwd=cwd,
                home=home,
                package_root=tmp / "not-a-checkout",
                environ={"XDG_CONFIG_HOME": str(xdg)},
            )
            self.assertEqual(
                paths,
                [
                    cwd / ".env",
                    xdg / "podclean" / ".env",
                    home / ".podclean" / ".env",
                ],
            )

    def test_podclean_env_is_highest_priority(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            explicit = tmp / "custom.env"
            cwd = tmp / "cwd"
            cwd.mkdir()
            paths = dotenv_search_paths(
                cwd=cwd,
                home=tmp / "home",
                package_root=tmp / "not-a-checkout",
                environ={PODCLEAN_ENV_VAR: str(explicit)},
            )
            self.assertEqual(paths[0], explicit)

    def test_source_checkout_env_is_included(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write(root / "pyproject.toml", '[project]\nname = "podclean"\n')
            _write(root / "podclean" / "__init__.py", "")
            cwd = root / "elsewhere"
            cwd.mkdir()
            paths = dotenv_search_paths(
                cwd=cwd,
                home=root / "home",
                package_root=root,
                environ={},
            )
            self.assertIn(root / ".env", paths)

    def test_duplicate_cwd_and_checkout_is_deduped(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write(root / "pyproject.toml", '[project]\nname = "podclean"\n')
            _write(root / "podclean" / "__init__.py", "")
            paths = dotenv_search_paths(
                cwd=root,
                home=root / "home",
                package_root=root,
                environ={},
            )
            self.assertEqual(paths.count(root / ".env"), 1)


class DotenvLayeringTest(TestCase):
    def setUp(self) -> None:
        self._keys = ("GEMINI_API_KEY", "WHISPER_MODEL", PODCLEAN_ENV_VAR)
        self._saved = {key: os.environ[key] for key in self._keys if key in os.environ}
        for key in self._keys:
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        for key in self._keys:
            os.environ.pop(key, None)
        os.environ.update(self._saved)

    def test_cwd_overrides_user_config_and_user_config_fills_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            cwd_env = _write(tmp / "cwd" / ".env", "WHISPER_MODEL=small\n")
            xdg_env = _write(
                tmp / "xdg" / "podclean" / ".env",
                "GEMINI_API_KEY=from-xdg\nWHISPER_MODEL=large-v3-turbo\n",
            )
            loaded = load_dotenv_files([cwd_env, xdg_env])
            self.assertEqual(loaded, [cwd_env, xdg_env])
            self.assertEqual(os.environ["WHISPER_MODEL"], "small")
            self.assertEqual(os.environ["GEMINI_API_KEY"], "from-xdg")

    def test_existing_environment_wins_over_files(self) -> None:
        os.environ["GEMINI_API_KEY"] = "from-process"
        with tempfile.TemporaryDirectory() as raw:
            env_file = _write(Path(raw) / ".env", "GEMINI_API_KEY=from-file\n")
            load_dotenv_files([env_file])
            self.assertEqual(os.environ["GEMINI_API_KEY"], "from-process")


class ConfigValidateMessageTest(TestCase):
    def test_missing_api_key_mentions_user_config_path(self) -> None:
        saved = os.environ.pop("GEMINI_API_KEY", None)
        try:
            cfg = Config(gemini_api_key="")
            errors = cfg.validate()
            self.assertTrue(any("~/.config/podclean/.env" in err for err in errors))
        finally:
            if saved is not None:
                os.environ["GEMINI_API_KEY"] = saved


class LlmConfigTest(TestCase):
    def setUp(self) -> None:
        self._keys = (
            "GEMINI_API_KEY",
            "LLM_MODEL",
            "LLM_FALLBACK_MODEL",
            "LLM_TEMPERATURE",
            "LLM_THINKING_LEVEL",
            "PODCLEAN_RETENTION_DAYS",
            "BUFFER_SECONDS",
            "CROSSFADE_MS",
            "SNAP_WINDOW_SECONDS",
            "FADE_IN_MS",
            "FADE_OUT_MS",
            "DETECT_CHUNK_THRESHOLD_MINUTES",
            "DETECT_CHUNK_THRESHOLD_TOKENS",
            "CHUNK_DURATION_MINUTES",
            "CHUNK_OVERLAP_MINUTES",
            "LLM_RETRY_WAITS",
            "LLM_TIMEOUT_SECONDS",
            "EDGE_REFINE_MODE",
        )
        self._saved = {key: os.environ[key] for key in self._keys if key in os.environ}
        for key in self._keys:
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        for key in self._keys:
            os.environ.pop(key, None)
        os.environ.update(self._saved)

    def test_default_model_is_gemini_4_hydrogen(self) -> None:
        cfg = Config(gemini_api_key="k")
        self.assertEqual(cfg.llm_model, DEFAULT_LLM_MODEL)
        self.assertEqual(DEFAULT_LLM_MODEL, "gemini-4-hydrogen")
        self.assertEqual(cfg.llm_fallback_model, DEFAULT_LLM_FALLBACK_MODEL)
        self.assertEqual(DEFAULT_LLM_FALLBACK_MODEL, "gemini-3.8-flash")
        self.assertEqual(cfg.llm_thinking_level, "medium")
        self.assertEqual(cfg.retention_days, 14)
        self.assertEqual(cfg.buffer_seconds, 0.0)
        self.assertEqual(cfg.crossfade_ms, 80)
        self.assertEqual(cfg.snap_window_seconds, 1.0)
        self.assertTrue(cfg.word_timestamps)
        self.assertEqual(
            cfg.detect_chunk_threshold_minutes,
            DEFAULT_DETECT_CHUNK_THRESHOLD_MINUTES,
        )
        self.assertEqual(DEFAULT_DETECT_CHUNK_THRESHOLD_MINUTES, 180.0)
        self.assertEqual(
            cfg.detect_chunk_threshold_tokens,
            DEFAULT_DETECT_CHUNK_THRESHOLD_TOKENS,
        )
        self.assertEqual(DEFAULT_DETECT_CHUNK_THRESHOLD_TOKENS, 200_000)
        self.assertEqual(cfg.chunk_duration_minutes, DEFAULT_CHUNK_DURATION_MINUTES)
        self.assertEqual(DEFAULT_CHUNK_DURATION_MINUTES, 15)
        self.assertEqual(cfg.chunk_overlap_minutes, DEFAULT_CHUNK_OVERLAP_MINUTES)
        self.assertEqual(DEFAULT_CHUNK_OVERLAP_MINUTES, 1)
        self.assertEqual(cfg.llm_timeout_seconds, DEFAULT_LLM_TIMEOUT_SECONDS)
        self.assertEqual(DEFAULT_LLM_TIMEOUT_SECONDS, 600.0)

    def test_env_overrides_model_and_thinking(self) -> None:
        os.environ["LLM_MODEL"] = "gemini-3.8-flash"
        os.environ["LLM_FALLBACK_MODEL"] = "gemini-3.6-flash"
        os.environ["LLM_THINKING_LEVEL"] = "high"
        os.environ["LLM_TEMPERATURE"] = "0.2"
        os.environ["PODCLEAN_RETENTION_DAYS"] = "7"
        os.environ["DETECT_CHUNK_THRESHOLD_MINUTES"] = "90"
        os.environ["DETECT_CHUNK_THRESHOLD_TOKENS"] = "50000"
        os.environ["CHUNK_DURATION_MINUTES"] = "20"
        os.environ["CHUNK_OVERLAP_MINUTES"] = "2"
        cfg = Config(gemini_api_key="k")
        self.assertEqual(cfg.llm_model, "gemini-3.8-flash")
        self.assertEqual(cfg.llm_fallback_model, "gemini-3.6-flash")
        self.assertEqual(cfg.llm_thinking_level, "high")
        self.assertEqual(cfg.llm_temperature, 0.2)
        self.assertEqual(cfg.retention_days, 7)
        self.assertEqual(cfg.detect_chunk_threshold_minutes, 90.0)
        self.assertEqual(cfg.detect_chunk_threshold_tokens, 50_000)
        self.assertEqual(cfg.chunk_duration_minutes, 20)
        self.assertEqual(cfg.chunk_overlap_minutes, 2)

    def test_retry_waits_and_edge_mode_defaults(self) -> None:
        cfg = Config(gemini_api_key="k")
        self.assertEqual(cfg.llm_retry_waits, (15.0, 30.0, 60.0))
        self.assertEqual(cfg.edge_refine_mode, "batch")
        self.assertEqual(cfg.validate(), [])

    def test_retry_waits_and_edge_mode_from_env(self) -> None:
        os.environ["LLM_RETRY_WAITS"] = "5, 10"
        os.environ["EDGE_REFINE_MODE"] = "Per-Region"
        cfg = Config(gemini_api_key="k")
        self.assertEqual(cfg.llm_retry_waits, (5.0, 10.0))
        self.assertEqual(cfg.edge_refine_mode, "per-region")
        self.assertEqual(cfg.validate(), [])

    def test_invalid_retry_waits_and_edge_mode_fail_validate(self) -> None:
        os.environ["LLM_RETRY_WAITS"] = "soon"
        os.environ["EDGE_REFINE_MODE"] = "both"
        errors = Config(gemini_api_key="k").validate()
        self.assertTrue(any("LLM_RETRY_WAITS" in e for e in errors))
        self.assertTrue(any("EDGE_REFINE_MODE" in e for e in errors))

    def test_timeout_seconds_from_env(self) -> None:
        os.environ["LLM_TIMEOUT_SECONDS"] = "120"
        cfg = Config(gemini_api_key="k")
        self.assertEqual(cfg.llm_timeout_seconds, 120.0)
        self.assertEqual(cfg.validate(), [])

    def test_invalid_timeout_seconds_fail_validate(self) -> None:
        os.environ["LLM_TIMEOUT_SECONDS"] = "forever"
        errors = Config(gemini_api_key="k").validate()
        self.assertTrue(any("LLM_TIMEOUT_SECONDS" in e for e in errors))
        os.environ.pop("LLM_TIMEOUT_SECONDS", None)
        cfg = Config(gemini_api_key="k", llm_timeout_seconds=-1)
        self.assertTrue(any("LLM_TIMEOUT_SECONDS" in e for e in cfg.validate()))
        for value in ("inf", "nan", "-inf"):
            os.environ["LLM_TIMEOUT_SECONDS"] = value
            errors = Config(gemini_api_key="k").validate()
            self.assertTrue(
                any("LLM_TIMEOUT_SECONDS" in e for e in errors),
                msg=f"expected invalid timeout for {value!r}, got {errors}",
            )

    def test_invalid_temperature_is_reported_by_validate(self) -> None:
        os.environ["LLM_TEMPERATURE"] = "medium"
        cfg = Config(gemini_api_key="k")
        errors = cfg.validate()
        self.assertTrue(any("LLM_TEMPERATURE" in err for err in errors))

    def test_negative_retention_is_allowed(self) -> None:
        os.environ["PODCLEAN_RETENTION_DAYS"] = "-1"
        cfg = Config(gemini_api_key="k")
        self.assertEqual(cfg.retention_days, -1)
        self.assertFalse(any("RETENTION" in err for err in cfg.validate()))

    def test_invalid_chunk_settings_are_reported_by_validate(self) -> None:
        cfg = Config(
            gemini_api_key="k",
            detect_chunk_threshold_minutes=-1,
            chunk_duration_minutes=15,
            chunk_overlap_minutes=15,
        )
        errors = cfg.validate()
        self.assertTrue(any("DETECT_CHUNK_THRESHOLD_MINUTES" in err for err in errors))
        self.assertTrue(any("CHUNK_OVERLAP_MINUTES" in err for err in errors))

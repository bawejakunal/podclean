"""Configuration management for PodClean."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from podclean.formats import OUTPUT_FORMATS
from podclean.gemini import (
    DEFAULT_LLM_FALLBACK_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_RETRY_WAITS,
    DEFAULT_THINKING_LEVEL,
    parse_retry_waits,
    normalize_thinking_level,
)

# Detect sends the whole episode until duration or a token estimate exceeds
# these. 15-minute overlapping windows are only the fallback split, used
# when a transcript is long enough to justify more than one request.
DEFAULT_DETECT_CHUNK_THRESHOLD_MINUTES = 180.0
DEFAULT_DETECT_CHUNK_THRESHOLD_TOKENS = 200_000
DEFAULT_CHUNK_DURATION_MINUTES = 15
DEFAULT_CHUNK_OVERLAP_MINUTES = 1
from podclean.whisper_backend import (
    BackendName,
    WhisperSettings,
    backend_defaults,
    normalize_backend_name,
    platform_default_backend,
    resolve_whisper_backend,
)

# Explicit file path, e.g. PODCLEAN_ENV=/path/to/.env
PODCLEAN_ENV_VAR = "PODCLEAN_ENV"


def _package_root() -> Path:
    """Directory that contains the ``podclean`` package (repo root or site-packages)."""

    return Path(__file__).resolve().parent.parent


def is_source_checkout(root: Path) -> bool:
    """Return True when *root* looks like this project's source tree.

    Used so a wheel/tool install does not treat ``site-packages/.env`` as
    configuration, while an editable checkout still finds the repo ``.env``.
    """

    pyproject = root / "pyproject.toml"
    if not pyproject.is_file() or not (root / "podclean" / "__init__.py").is_file():
        return False
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return False
    return 'name = "podclean"' in text


def dotenv_search_paths(
    *,
    cwd: Path | None = None,
    home: Path | None = None,
    package_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return candidate ``.env`` paths, highest priority first.

    1. ``PODCLEAN_ENV`` (explicit file)
    2. ``.env`` in the current working directory
    3. ``$XDG_CONFIG_HOME/podclean/.env`` (default ``~/.config/podclean/.env``)
    4. ``~/.podclean/.env``
    5. Checkout-root ``.env`` when running from an editable/source install
    """

    env = os.environ if environ is None else environ
    cwd = Path.cwd() if cwd is None else cwd
    home = Path.home() if home is None else home
    package_root = _package_root() if package_root is None else package_root

    candidates: list[Path] = []

    explicit = (env.get(PODCLEAN_ENV_VAR) or "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())

    candidates.append(cwd / ".env")

    xdg = (env.get("XDG_CONFIG_HOME") or "").strip()
    config_home = Path(xdg).expanduser() if xdg else home / ".config"
    candidates.append(config_home / "podclean" / ".env")
    candidates.append(home / ".podclean" / ".env")

    if is_source_checkout(package_root):
        candidates.append(package_root / ".env")

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            key = path.expanduser().resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def load_dotenv_files(paths: list[Path] | None = None) -> list[Path]:
    """Load existing ``.env`` files, highest priority first.

    ``load_dotenv`` does not override variables already in the environment, so
    the first file that defines a key wins and later files fill gaps. Process
    environment variables always take precedence over every file.
    """

    if paths is None:
        paths = dotenv_search_paths()
    loaded: list[Path] = []
    for path in paths:
        if path.is_file():
            load_dotenv(path, override=False)
            loaded.append(path)
    return loaded


load_dotenv_files()


@dataclass
class Config:
    """Application configuration with sensible defaults."""

    # --- API ---
    gemini_api_key: str = ""

    # --- Transcription ---
    # Empty strings mean "apply backend-specific defaults" in __post_init__.
    whisper_backend: str = ""
    whisper_model: str = ""
    whisper_device: str = ""
    whisper_compute_type: str = ""
    vad_filter: bool = True
    word_timestamps: bool = True

    # --- Ad Detection ---
    llm_provider: str = "gemini"  # gemini, ollama, openai
    llm_model: str = DEFAULT_LLM_MODEL
    llm_fallback_model: str = DEFAULT_LLM_FALLBACK_MODEL
    # None means "unspecified": Gemini 2.5 gets temperature 0; Gemini 3+ omits it.
    llm_temperature: float | None = None
    llm_thinking_level: str = DEFAULT_THINKING_LEVEL
    detection_confidence_threshold: float = 0.6
    # Chunk only when the episode is longer than this (or the token estimate).
    detect_chunk_threshold_minutes: float = DEFAULT_DETECT_CHUNK_THRESHOLD_MINUTES
    detect_chunk_threshold_tokens: int = DEFAULT_DETECT_CHUNK_THRESHOLD_TOKENS
    # Window size / overlap used only after the threshold is exceeded.
    chunk_duration_minutes: int = DEFAULT_CHUNK_DURATION_MINUTES
    chunk_overlap_minutes: int = DEFAULT_CHUNK_OVERLAP_MINUTES
    verification_pass: bool = True
    # "batch": one Gemini call refines every region. "per-region": the older
    # one-call-per-ad path (EDGE_REFINE_MODE).
    edge_refine_mode: str = "batch"
    # Seconds to wait before each retry of a 429/503, timeout, or dropped
    # connection on one model, then fall back (LLM_RETRY_WAITS="15,30,60";
    # "0" means no retries).
    llm_retry_waits: tuple[float, ...] = DEFAULT_RETRY_WAITS
    # Per-request HTTP timeout for Gemini (LLM_TIMEOUT_SECONDS). 0 disables.
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    min_ad_seconds: float = 10.0
    max_ad_seconds: float = 300.0

    # --- Audio Processing ---
    output_format: str = "mp3"
    output_bitrate: str = "192k"
    crossfade_ms: int = 80
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    buffer_seconds: float = 0.0  # extra pad before/after ad cuts; 0 uses word edges
    snap_window_seconds: float = 1.0
    snap_silence_dbfs: float = -40.0

    # --- Cloud / Notifications ---
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_bucket_name: str = ""
    aws_region_name: str = "us-east-1"
    
    resend_api_key: str = ""
    resend_from_email: str = ""
    email_recipient: str = ""

    # --- Paths / retention ---
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".podclean" / "cache")
    output_dir: Path = field(default_factory=lambda: Path.cwd() / "output")
    models_dir: Path = field(
        default_factory=lambda: Path.home() / ".podclean" / "models"
    )
    runs_dir: Path = field(default_factory=lambda: Path.home() / ".podclean" / "runs")
    metrics_path: Path = field(
        default_factory=lambda: Path.home() / ".podclean" / "metrics.jsonl"
    )
    retention_days: int = 14

    def __post_init__(self) -> None:
        # Load from environment variables (override defaults)
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", self.gemini_api_key)
        self._apply_whisper_settings()
        self._apply_llm_settings()
        self.output_format = os.getenv("OUTPUT_FORMAT", self.output_format)
        self.output_bitrate = os.getenv("OUTPUT_BITRATE", self.output_bitrate)

        crossfade_env = os.getenv("CROSSFADE_MS")
        if crossfade_env:
            self.crossfade_ms = int(crossfade_env)
        fade_in_env = os.getenv("FADE_IN_MS")
        if fade_in_env:
            self.fade_in_ms = int(fade_in_env)
        fade_out_env = os.getenv("FADE_OUT_MS")
        if fade_out_env:
            self.fade_out_ms = int(fade_out_env)
        buffer_env = os.getenv("BUFFER_SECONDS")
        if buffer_env:
            self.buffer_seconds = float(buffer_env)
        snap_env = os.getenv("SNAP_WINDOW_SECONDS")
        if snap_env:
            self.snap_window_seconds = float(snap_env)
        silence_env = os.getenv("SNAP_SILENCE_DBFS")
        if silence_env:
            self.snap_silence_dbfs = float(silence_env)

        runs_dir_env = (os.getenv("PODCLEAN_RUNS_DIR") or "").strip()
        if runs_dir_env:
            self.runs_dir = Path(runs_dir_env).expanduser()
        metrics_env = (os.getenv("PODCLEAN_METRICS_PATH") or "").strip()
        if metrics_env:
            self.metrics_path = Path(metrics_env).expanduser()
        retention_env = os.getenv("PODCLEAN_RETENTION_DAYS")
        if retention_env:
            self.retention_days = int(retention_env)

        self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID", self.aws_access_key_id)
        self.aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY", self.aws_secret_access_key)
        self.aws_bucket_name = os.getenv("AWS_BUCKET_NAME", self.aws_bucket_name)
        self.aws_region_name = os.getenv("AWS_REGION_NAME", self.aws_region_name)
        
        self.resend_api_key = os.getenv("RESEND_API_KEY", self.resend_api_key)
        self.resend_from_email = os.getenv("RESEND_FROM_EMAIL", self.resend_from_email)
        self.email_recipient = os.getenv("EMAIL_RECIPIENT", self.email_recipient)

        # Ensure directories exist
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def validate(self) -> list[str]:
        """Return a list of configuration errors (empty = valid)."""
        errors = []
        if not self.gemini_api_key:
            errors.append(
                "GEMINI_API_KEY is not set. "
                "Get a free key at https://aistudio.google.com/apikey "
                "and set it in ~/.config/podclean/.env, a local .env, "
                "or as an environment variable."
            )

        if self.output_format not in OUTPUT_FORMATS:
            errors.append(
                f"Invalid output format: {self.output_format!r}. "
                f"Choose from: {', '.join(OUTPUT_FORMATS)}"
            )

        raw_backend = getattr(self, "_whisper_backend_override", "") or ""
        if raw_backend and normalize_backend_name(raw_backend) is None:
            errors.append(
                f"Invalid WHISPER_BACKEND={raw_backend!r}. "
                "Use 'mlx' or 'faster-whisper'."
            )

        if getattr(self, "_llm_temperature_error", None):
            errors.append(
                f"Invalid LLM_TEMPERATURE={self._llm_temperature_error!r}. "
                "Use a number between 0 and 2."
            )
        if getattr(self, "_llm_retry_waits_error", None):
            errors.append(
                f"Invalid LLM_RETRY_WAITS={self._llm_retry_waits_error!r}. "
                "Use comma-separated seconds such as 15,30,60 (or 0 for none)."
            )
        if getattr(self, "_llm_timeout_error", None):
            errors.append(
                f"Invalid LLM_TIMEOUT_SECONDS={self._llm_timeout_error!r}. "
                "Use a number of seconds (0 disables the timeout)."
            )
        timeout = self.llm_timeout_seconds
        if timeout != timeout or timeout == float("inf") or timeout < 0:
            errors.append("LLM_TIMEOUT_SECONDS must be a finite number >= 0.")
        if self.edge_refine_mode not in ("batch", "per-region"):
            errors.append(
                f"Invalid EDGE_REFINE_MODE={self.edge_refine_mode!r}. "
                "Use 'batch' or 'per-region'."
            )
        if self.crossfade_ms < 0:
            errors.append("CROSSFADE_MS must be >= 0.")
        if self.buffer_seconds < 0:
            errors.append("BUFFER_SECONDS must be >= 0.")
        if self.snap_window_seconds < 0:
            errors.append("SNAP_WINDOW_SECONDS must be >= 0.")
        if self.min_ad_seconds < 0:
            errors.append("MIN_AD_SECONDS must be >= 0.")
        if self.max_ad_seconds <= 0:
            errors.append("MAX_AD_SECONDS must be > 0.")
        if self.min_ad_seconds > self.max_ad_seconds:
            errors.append("MIN_AD_SECONDS cannot exceed MAX_AD_SECONDS.")
        if self.detect_chunk_threshold_minutes < 0:
            errors.append("DETECT_CHUNK_THRESHOLD_MINUTES must be >= 0.")
        if self.detect_chunk_threshold_tokens < 0:
            errors.append("DETECT_CHUNK_THRESHOLD_TOKENS must be >= 0.")
        if self.chunk_duration_minutes <= 0:
            errors.append("CHUNK_DURATION_MINUTES must be > 0.")
        if self.chunk_overlap_minutes < 0:
            errors.append("CHUNK_OVERLAP_MINUTES must be >= 0.")
        if (
            self.chunk_duration_minutes > 0
            and self.chunk_overlap_minutes >= self.chunk_duration_minutes
        ):
            errors.append(
                "CHUNK_OVERLAP_MINUTES must be smaller than CHUNK_DURATION_MINUTES."
            )
        try:
            normalize_thinking_level(self.llm_thinking_level)
        except ValueError as exc:
            errors.append(str(exc))
        if self.llm_temperature is not None and not (0.0 <= self.llm_temperature <= 2.0):
            errors.append("LLM_TEMPERATURE must be between 0 and 2.")
        return errors

    def _apply_whisper_settings(self) -> None:
        """Resolve backend and fill model/device/compute defaults."""

        raw_backend = (
            os.getenv("WHISPER_BACKEND", "").strip()
            or (self.whisper_backend.strip() if self.whisper_backend else "")
            or None
        )
        self._whisper_backend_override = raw_backend or ""
        try:
            self.whisper_backend = resolve_whisper_backend(raw_backend)
        except ValueError:
            # Keep a usable fallback so validate() can report the bad value.
            self.whisper_backend = platform_default_backend()

        # Explicit choices are remembered separately so whisper_settings_for()
        # can re-derive defaults for a different backend.
        self._whisper_model_override = os.getenv("WHISPER_MODEL") or self.whisper_model
        self._whisper_device_override = (
            os.getenv("WHISPER_DEVICE") or self.whisper_device
        )
        self._whisper_compute_type_override = (
            os.getenv("WHISPER_COMPUTE_TYPE") or self.whisper_compute_type
        )

        settings = self.whisper_settings_for(self.whisper_backend)  # type: ignore[arg-type]
        self.whisper_model = settings.model
        self.whisper_device = settings.device
        self.whisper_compute_type = settings.compute_type

    def _apply_llm_settings(self) -> None:
        """Fill LLM model / thinking / temperature from the environment."""
        model = (os.getenv("LLM_MODEL") or "").strip()
        if model:
            self.llm_model = model
        fallback = os.getenv("LLM_FALLBACK_MODEL")
        if fallback is not None:
            self.llm_fallback_model = fallback.strip()
        thinking = (os.getenv("LLM_THINKING_LEVEL") or "").strip()
        if thinking:
            self.llm_thinking_level = thinking
        temp_raw = os.getenv("LLM_TEMPERATURE")
        self._llm_temperature_error: str | None = None
        if temp_raw is not None and temp_raw.strip() != "":
            try:
                self.llm_temperature = float(temp_raw)
            except ValueError:
                self._llm_temperature_error = temp_raw
        self._llm_retry_waits_error: str | None = None
        waits_raw = os.getenv("LLM_RETRY_WAITS")
        if waits_raw is not None and waits_raw.strip() != "":
            try:
                self.llm_retry_waits = parse_retry_waits(waits_raw)
            except ValueError:
                self._llm_retry_waits_error = waits_raw
        self._llm_timeout_error: str | None = None
        timeout_raw = os.getenv("LLM_TIMEOUT_SECONDS")
        if timeout_raw is not None and timeout_raw.strip() != "":
            try:
                self.llm_timeout_seconds = float(timeout_raw)
            except ValueError:
                self._llm_timeout_error = timeout_raw
        edge_mode = (os.getenv("EDGE_REFINE_MODE") or "").strip().lower()
        if edge_mode:
            self.edge_refine_mode = edge_mode
        min_ad = os.getenv("MIN_AD_SECONDS")
        if min_ad:
            self.min_ad_seconds = float(min_ad)
        max_ad = os.getenv("MAX_AD_SECONDS")
        if max_ad:
            self.max_ad_seconds = float(max_ad)
        threshold_min = os.getenv("DETECT_CHUNK_THRESHOLD_MINUTES")
        if threshold_min:
            self.detect_chunk_threshold_minutes = float(threshold_min)
        threshold_tok = os.getenv("DETECT_CHUNK_THRESHOLD_TOKENS")
        if threshold_tok:
            self.detect_chunk_threshold_tokens = int(threshold_tok)
        chunk_dur = os.getenv("CHUNK_DURATION_MINUTES")
        if chunk_dur:
            self.chunk_duration_minutes = int(chunk_dur)
        chunk_overlap = os.getenv("CHUNK_OVERLAP_MINUTES")
        if chunk_overlap:
            self.chunk_overlap_minutes = int(chunk_overlap)

    def whisper_settings_for(self, backend: BackendName) -> WhisperSettings:
        """Return the model/device/compute to use when running *backend*.

        Explicit settings (env vars or constructor overrides) always win;
        anything unset falls back to that backend's defaults, so switching
        backends never carries over an incompatible model or device.
        """

        defaults = backend_defaults(backend)
        return WhisperSettings(
            model=self._whisper_model_override or defaults.model,
            device=self._whisper_device_override or defaults.device,
            compute_type=self._whisper_compute_type_override or defaults.compute_type,
        )


# Singleton config
_config: Config | None = None


def get_config(**overrides: object) -> Config:
    """Get or create the global config, with optional overrides."""
    global _config
    if _config is None or overrides:
        _config = Config(**overrides)  # type: ignore[arg-type]
    return _config

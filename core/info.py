"""Central configuration. Every value comes from the environment (.env supported)."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_DIR = Path(__file__).resolve().parent.parent
load_dotenv(REPO_DIR / ".env")

log = logging.getLogger(__name__)


def _str(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        log.warning("Invalid integer for %s=%r, using default %s", name, raw, default)
        return default


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        log.warning("Invalid number for %s=%r, using default %s", name, raw, default)
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _admins(raw: str) -> list[int]:
    result: list[int] = []
    for chunk in raw.replace(" ", "").split(","):
        if not chunk:
            continue
        try:
            result.append(int(chunk))
        except ValueError:
            log.warning("Ignoring invalid admin id: %r", chunk)
    return result


# tile         -> RealESRGAN tile size (0 would mean no tiling; we never use 0)
# face         -> allow GFPGAN on this profile
# workers      -> hard cap on concurrent enhancement jobs
# max_long_side-> absolute output cap for 4K/8K requests
# max_output_pixels -> total pixel budget of the produced file
# model_max_input_pixels -> input is downscaled to this before a 4x model pass
# model        -> default upscaler weight
PROFILES: dict[str, dict] = {
    "low": {
        "tile": 128,
        "tile_pad": 8,
        "face": False,
        "workers": 1,
        "max_long_side": 3840,
        "max_output_pixels": 8_300_000,
        "model_max_input_pixels": 500_000,
        "model": "realesr-general-x4v3",
    },
    "medium": {
        "tile": 256,
        "tile_pad": 12,
        "face": True,
        "workers": 2,
        "max_long_side": 7680,
        "max_output_pixels": 33_000_000,
        "model_max_input_pixels": 1_000_000,
        "model": "realesr-general-x4v3",
    },
    "high": {
        "tile": 512,
        "tile_pad": 16,
        "face": True,
        "workers": 3,
        "max_long_side": 7680,
        "max_output_pixels": 36_000_000,
        "model_max_input_pixels": 2_250_000,
        "model": "RealESRGAN_x4plus",
    },
}


class Settings:
    """Immutable snapshot of the environment, read once at import time."""

    def __init__(self) -> None:
        # --- Telegram ---
        self.API_ID: int = _int("API_ID", 0)
        self.API_HASH: str = _str("API_HASH")
        self.BOT_TOKEN: str = _str("BOT_TOKEN")
        self.ADMINS: list[int] = _admins(_str("ADMINS"))
        self.FORCE_SUB_CHANNEL: str = _str("FORCE_SUB_CHANNEL")

        # --- Storage ---
        self.MONGO_URI: str = _str("MONGO_URI", "mongodb://localhost:27017")
        self.DB_NAME: str = _str("DB_NAME", "imageenhancer")

        # --- Engine / resources ---
        self.ENGINE: str = _str("ENGINE", "auto").lower()
        if self.ENGINE not in ("auto", "opencv", "realesrgan"):
            log.warning("Unknown ENGINE=%r, using auto", self.ENGINE)
            self.ENGINE = "auto"

        profile_name = _str("RESOURCE_PROFILE", "medium").lower()
        if profile_name not in PROFILES:
            log.warning("Unknown RESOURCE_PROFILE=%r, using medium", profile_name)
            profile_name = "medium"
        self.PROFILE_NAME: str = profile_name
        self.PROFILE: dict = dict(PROFILES[profile_name])

        tile_override = _int("TILE_SIZE", 0)
        if tile_override > 0:
            self.PROFILE["tile"] = tile_override
        self.TILE_SIZE: int = int(self.PROFILE["tile"])
        self.TILE_PAD: int = max(4, _int("TILE_PAD", int(self.PROFILE["tile_pad"])))

        # --- Models ---
        self.MODELS_DIR: Path = Path(_str("MODELS_DIR", str(REPO_DIR / "models")))
        self.AUTO_DOWNLOAD_MODELS: bool = _bool("AUTO_DOWNLOAD_MODELS", True)
        self.MIN_FREE_DISK_MB: int = max(0, _int("MIN_FREE_DISK_MB", 1024))
        self.MODEL_IDLE_UNLOAD_SECONDS: int = max(0, _int("MODEL_IDLE_UNLOAD_SECONDS", 600))
        self.TORCH_THREADS: int = max(0, _int("TORCH_THREADS", 0))
        self.HALF_PRECISION: bool = _bool("HALF_PRECISION", True)

        # --- Face restoration ---
        self.FACE_RESTORE: str = _str("FACE_RESTORE", "auto").lower()  # auto|on|off
        self.FACE_MODEL: str = _str("FACE_MODEL", "gfpgan").lower()
        self.FACE_FIDELITY: float = min(1.0, max(0.0, _float("FACE_FIDELITY", 0.65)))
        self.FACE_BLEND: float = min(1.0, max(0.0, _float("FACE_BLEND", 0.65)))
        self.FACE_MAX_SIDE: int = max(512, _int("FACE_MAX_SIDE", 2048))

        # --- Output sizes ---
        self.LONG_SIDE_4K: int = max(1024, _int("LONG_SIDE_4K", 3840))
        self.LONG_SIDE_8K: int = max(2048, _int("LONG_SIDE_8K", 7680))

        # --- Limits / behaviour ---
        self.DAILY_LIMIT: int = _int("DAILY_LIMIT", 10)
        self.WORKERS: int = max(1, min(_int("WORKERS", 2), int(self.PROFILE["workers"])))
        self.MAX_IMAGE_MB: int = max(1, _int("MAX_IMAGE_MB", 10))
        self.MAX_IMAGE_PIXELS: int = max(100_000, _int("MAX_IMAGE_PIXELS", 25_000_000))
        self.MAX_IMAGE_BYTES: int = self.MAX_IMAGE_MB * 1024 * 1024
        self.RESULT_TTL_MINUTES: int = max(1, _int("RESULT_TTL_MINUTES", 30))
        self.CLEANUP_INTERVAL_SECONDS: int = max(60, _int("CLEANUP_INTERVAL_SECONDS", 600))

        # --- Colour / detail strengths (0 disables a step) ---
        self.COLOUR_WHITE_BALANCE: float = _float("COLOUR_WHITE_BALANCE", 0.5)
        self.COLOUR_LEVELS: float = _float("COLOUR_LEVELS", 0.5)          # percentile clip
        self.COLOUR_CLAHE: float = _float("COLOUR_CLAHE", 1.6)
        self.COLOUR_SHADOW_LIFT: float = _float("COLOUR_SHADOW_LIFT", 0.12)
        self.COLOUR_HIGHLIGHT_RECOVERY: float = _float("COLOUR_HIGHLIGHT_RECOVERY", 0.10)
        self.COLOUR_VIBRANCE: float = _float("COLOUR_VIBRANCE", 0.18)
        self.COLOUR_SATURATION: float = _float("COLOUR_SATURATION", 0.04)

        self.DENOISE_STRENGTH: float = _float("DENOISE_STRENGTH", 6.0)
        self.DEBlock_STRENGTH: float = _float("DEBLOCK_STRENGTH", 0.6)
        self.SHARPEN_AMOUNT: float = _float("SHARPEN_AMOUNT", 0.55)
        self.SHARPEN_RADIUS: float = _float("SHARPEN_RADIUS", 1.1)
        self.SHARPEN_THRESHOLD: float = _float("SHARPEN_THRESHOLD", 2.0)

        # --- Web ---
        self.BASE_URL: str = _str("BASE_URL").rstrip("/")
        self.PORT: int = _int("PORT", 8000)
        self.SECRET_KEY: str = hashlib.sha256(
            (self.BOT_TOKEN or "image-enhancer-dev-secret").encode()
        ).hexdigest()

        # --- Filesystem ---
        self.TMP_DIR: Path = Path(_str("TMP_DIR", "/tmp")) / "imageenhancer"

        # Backwards-compatible alias used by a couple of call sites.
        self.DEBlock_STRENGTH = self.DEBlock_STRENGTH  # noqa: PLW0127

    @property
    def bot_enabled(self) -> bool:
        return bool(self.API_ID and self.API_HASH and self.BOT_TOKEN)

    @property
    def deblock_strength(self) -> float:
        return self.DEBlock_STRENGTH

    def summary(self) -> dict:
        return {
            "engine": self.ENGINE,
            "profile": self.PROFILE_NAME,
            "tile": self.TILE_SIZE,
            "workers": self.WORKERS,
            "face_restore": self.FACE_RESTORE,
            "daily_limit": self.DAILY_LIMIT,
            "max_image_mb": self.MAX_IMAGE_MB,
            "result_ttl_minutes": self.RESULT_TTL_MINUTES,
            "bot_enabled": self.bot_enabled,
            "models_dir": str(self.MODELS_DIR),
        }


settings = Settings()

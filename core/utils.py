"""Filesystem, download, image-validation and auth helpers."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import hmac
import logging
import os
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image, UnidentifiedImageError

from core.info import settings

log = logging.getLogger(__name__)

CHUNK = 1 << 20


# ------------------------------------------------------------------ basics
def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def gc_hint() -> None:
    gc.collect()


def available_ram_mb() -> float:
    try:
        import psutil

        return float(psutil.virtual_memory().available) / (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 2048.0


def free_disk_mb(path: Path) -> float:
    try:
        target = path if path.exists() else path.parent
        usage = __import__("shutil").disk_usage(str(target))
        return float(usage.free) / (1024 * 1024)
    except Exception:  # noqa: BLE001
        log.warning("Could not read free disk space for %s", path)
        return 0.0


# ----------------------------------------------------------- temp storage
def tmp_dir() -> Path:
    path = settings.TMP_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_temp_path(suffix: str = ".png") -> str:
    if not suffix.startswith("."):
        suffix = "." + suffix
    return str(tmp_dir() / f"{uuid.uuid4().hex}{suffix}")


def remove(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        log.warning("Could not delete %s: %s", path, exc)


def clean_temp_dir(max_age_minutes: int) -> int:
    root = settings.TMP_DIR
    if not root.exists():
        return 0
    cutoff = time.time() - max(1, max_age_minutes) * 60
    removed = 0
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        log.warning("Could not list %s: %s", root, exc)
        return 0
    for entry in entries:
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    if removed:
        log.info("Cleaned %d stale temp file(s)", removed)
    return removed


def schedule_cleanup(paths: Iterable[str], delay_seconds: int) -> None:
    items = [p for p in paths if p]
    if not items:
        return

    async def _cleanup() -> None:
        try:
            await asyncio.sleep(max(1, delay_seconds))
        finally:
            for item in items:
                remove(item)

    try:
        asyncio.get_running_loop().create_task(_cleanup())
    except RuntimeError:
        for item in items:
            remove(item)


def validate_image(path: str, max_bytes: int, max_pixels: int) -> tuple[int, int]:
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise ValueError("The uploaded file could not be read.") from exc
    if size == 0:
        raise ValueError("The uploaded file is empty.")
    if size > max_bytes:
        raise ValueError(
            f"The image is too large ({format_bytes(size)}). "
            f"Maximum is {format_bytes(max_bytes)}."
        )
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as probe:
            width, height = probe.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("That file is not a valid image.") from exc
    if width < 8 or height < 8:
        raise ValueError("The image is too small to enhance.")
    if width * height > max_pixels:
        raise ValueError(
            f"The image is too big ({width}x{height}). Maximum is {max_pixels:,} pixels."
        )
    return width, height


# -------------------------------------------------------------- downloads
def download_file(url: str, dest: str, min_bytes: int = 0, retries: int = 3) -> str:
    """Download ``url`` to ``dest`` atomically, verifying a minimum size."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    log.info("Downloading %s -> %s", url, dest_path.name)
    last_error: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "EnhancerV1/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part_path, "wb") as handle:
                total = int(response.headers.get("Content-Length") or 0)
                written = 0
                last_log = 0
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    handle.write(chunk)
                    written += len(chunk)
                    if total and written - last_log >= 20 * CHUNK:
                        last_log = written
                        log.info("  %s / %s (%.0f%%)", format_bytes(written),
                                 format_bytes(total), 100.0 * written / total)
            size = part_path.stat().st_size
            if min_bytes and size < min_bytes:
                raise RuntimeError(f"file too small ({size} < {min_bytes} bytes)")
            part_path.replace(dest_path)
            log.info("Saved %s (%s)", dest_path.name, format_bytes(size))
            return str(dest_path)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            log.warning("Download attempt %d/%d failed: %s", attempt, retries, exc)
            remove(str(part_path))
            time.sleep(2 * attempt)

    raise RuntimeError(f"could not download {url}: {last_error}")


# ------------------------------------------------------- telegram login
def verify_telegram_auth(data: dict, bot_token: str, max_age: int = 86_400) -> Optional[int]:
    """Validate a Telegram Login Widget payload, returning the user id."""
    if not bot_token:
        return None
    received = data.get("hash")
    if not received:
        return None
    try:
        auth_date = int(data.get("auth_date", "0"))
    except (TypeError, ValueError):
        return None
    if auth_date <= 0 or abs(time.time() - auth_date) > max_age:
        log.info("Telegram auth rejected: stale auth_date")
        return None

    check_string = "\n".join(
        f"{key}={value}" for key, value in sorted(data.items()) if key != "hash"
    )
    secret = hashlib.sha256(bot_token.encode()).digest()
    expected = hmac.new(secret, check_string.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(received)):
        log.warning("Telegram auth rejected: hash mismatch")
        return None
    try:
        return int(data["id"])
    except (KeyError, ValueError):
        return None


def absolute_url(base_url: str, path: str) -> str:
    if not base_url:
        return path
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"

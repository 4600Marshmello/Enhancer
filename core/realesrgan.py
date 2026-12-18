"""Local neural engine: Real-ESRGAN upscaling + GFPGAN face restoration.

No external API. Weights are downloaded once into ``MODELS_DIR``, verified by
size, loaded lazily and released when idle.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from core import utils
from core.base import EnhanceError
from core.info import settings

log = logging.getLogger(__name__)

MODELS: dict[str, dict[str, Any]] = {
    "realesr-general-x4v3": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "filename": "realesr-general-x4v3.pth",
        "min_bytes": 3_000_000,
        "arch": "srvgg",
        "label": "Real-ESRGAN compact (general-x4v3)",
        "kind": "upscaler",
    },
    "RealESRGAN_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "filename": "RealESRGAN_x4plus.pth",
        "min_bytes": 55_000_000,
        "arch": "rrdb",
        "label": "Real-ESRGAN x4plus",
        "kind": "upscaler",
    },
    "RealESRGAN_x4plus_anime_6B": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "min_bytes": 15_000_000,
        "arch": "rrdb_anime",
        "label": "Real-ESRGAN anime 6B",
        "kind": "upscaler",
    },
    "GFPGANv1.4": {
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "filename": "GFPGANv1.4.pth",
        "min_bytes": 300_000_000,
        "arch": "gfpgan",
        "label": "GFPGAN v1.4",
        "kind": "face",
    },
}

_torch_state: Optional[bool] = None


def torch_available() -> bool:
    """True when torch + realesrgan + basicsr can be imported."""
    global _torch_state
    if _torch_state is not None:
        return _torch_state
    try:
        import torch  # noqa: F401
        import basicsr  # noqa: F401
        import realesrgan  # noqa: F401
        _torch_state = True
    except Exception as exc:  # noqa: BLE001
        log.warning("Neural stack unavailable (%s) - using the OpenCV pipeline", exc)
        _torch_state = False
    return _torch_state


def models_dir() -> Path:
    path = settings.MODELS_DIR
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.error("Cannot create models directory %s: %s", path, exc)
    return path


def model_path(name: str) -> Optional[str]:
    spec = MODELS.get(name)
    if spec is None:
        return None
    return str(models_dir() / spec["filename"])


def ensure_model(name: str) -> Optional[str]:
    """Return the local weight path, downloading it once if needed."""
    spec = MODELS.get(name)
    if spec is None:
        log.error("Unknown model %r", name)
        return None

    path = models_dir() / spec["filename"]
    if path.exists():
        size = path.stat().st_size
        if size >= spec["min_bytes"]:
            return str(path)
        log.warning("Model %s looks incomplete (%d bytes), re-downloading", name, size)
        utils.remove(str(path))

    if not settings.AUTO_DOWNLOAD_MODELS:
        log.error(
            "Model %s missing at %s and AUTO_DOWNLOAD_MODELS=0. "
            "Place the file manually or enable downloads.", name, path,
        )
        return None

    needed_mb = spec["min_bytes"] * 3 / (1024 * 1024)
    free_mb = utils.free_disk_mb(models_dir())
    if free_mb < max(needed_mb, settings.MIN_FREE_DISK_MB):
        log.error(
            "Not enough disk for %s: %.0f MB free, need about %.0f MB",
            name, free_mb, max(needed_mb, settings.MIN_FREE_DISK_MB),
        )
        return None

    log.info("Downloading model %s (%s)", name, spec["label"])
    try:
        utils.download_file(spec["url"], str(path), min_bytes=spec["min_bytes"])
    except Exception:  # noqa: BLE001
        log.exception("Could not download model %s", name)
        return None
    return str(path)


def pick_upscaler(image_type: str) -> str:
    """Which weight set to try first for this image type."""
    if image_type == "anime" and MODELS["RealESRGAN_x4plus_anime_6B"]["filename"]:
        return "RealESRGAN_x4plus_anime_6B"
    if settings.PROFILE_NAME == "high":
        return "RealESRGAN_x4plus"
    return settings.PROFILE["model"]


def _free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


class ModelHub:
    """Owns the heavy objects. One instance, guarded by a lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._upsampler = None
        self._upsampler_name = ""
        self._face = None
        self._last_used = 0.0
        self._device = "cpu"
        self._threads_set = False

    # ------------------------------------------------------------ helpers
    def _prepare_torch(self) -> None:
        import torch

        if not self._threads_set:
            count = settings.TORCH_THREADS or min(4, os.cpu_count() or 1)
            torch.set_num_threads(max(1, int(count)))
            self._threads_set = True
        if torch.cuda.is_available():
            self._device = "cuda"

    def _effective_tile(self) -> int:
        tile = max(64, int(settings.TILE_SIZE))
        free_ram = utils.available_ram_mb()
        if free_ram < 1200:
            tile = min(tile, 128)
        elif free_ram < 2500:
            tile = min(tile, 256)
        return tile

    # ---------------------------------------------------------- upscalers
    def _build_upsampler(self, name: str):
        self._prepare_torch()
        path = ensure_model(name)
        if path is None:
            return None

        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        from realesrgan.archs.srvgg_arch import SRVGGNetCompact

        spec = MODELS[name]
        arch = spec["arch"]
        if arch == "srvgg":
            model = SRVGGNetCompact(
                num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"
            )
        elif arch == "rrdb_anime":
            model = RRDBNet(
                num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4
            )
        else:
            model = RRDBNet(
                num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4
            )

        tile = self._effective_tile()
        half = self._device == "cuda" and settings.HALF_PRECISION
        log.info(
            "Loading %s (tile=%d, pad=%d, device=%s, half=%s)",
            spec["label"], tile, settings.TILE_PAD, self._device, half,
        )
        return RealESRGANer(
            scale=4,
            model_path=path,
            model=model,
            tile=tile,
            tile_pad=settings.TILE_PAD,
            pre_pad=0,
            half=half,
            device=self._device,
        )

    def upsampler(self, name: str):
        with self._lock:
            if self._upsampler is not None and self._upsampler_name == name:
                self._last_used = time.time()
                return self._upsampler
            self._release_upsampler()
            try:
                self._upsampler = self._build_upsampler(name)
            except Exception:  # noqa: BLE001
                log.exception("Could not initialise upscaler %s", name)
                self._upsampler = None
            self._upsampler_name = name if self._upsampler is not None else ""
            self._last_used = time.time()
            return self._upsampler

    def upscale(self, image: np.ndarray, name: str, target_long: int) -> Optional[np.ndarray]:
        """Neural upscale, then exact resize. Returns None when unavailable."""
        height, width = image.shape[:2]
        current = max(height, width)
        if target_long <= current:
            return image

        max_input = int(settings.PROFILE["model_max_input_pixels"])
        work = image
        if height * width > max_input:
            ratio = (max_input / float(height * width)) ** 0.5
            work = cv2.resize(
                image,
                (max(1, int(width * ratio)), max(1, int(height * ratio))),
                interpolation=cv2.INTER_AREA,
            )
            log.info(
                "Model input downscaled %dx%d -> %dx%d to stay inside the RAM budget",
                width, height, work.shape[1], work.shape[0],
            )

        upsampler = self.upsampler(name)
        if upsampler is None and name != settings.PROFILE["model"]:
            log.warning("Falling back from %s to %s", name, settings.PROFILE["model"])
            upsampler = self.upsampler(settings.PROFILE["model"])
        if upsampler is None:
            return None

        try:
            result = upsampler.enhance(work, outscale=4)
        except RuntimeError as exc:
            log.exception("Real-ESRGAN failed (out of memory?)")
            _free_memory()
            raise EnhanceError(
                "The upscaler ran out of memory on this image. "
                "Try 4K instead of 8K, or a lower RESOURCE_PROFILE."
            ) from exc
        finally:
            self._last_used = time.time()

        if isinstance(result, tuple):
            result = result[0]
        if result is None:
            return None

        _free_memory()
        return result

    # ------------------------------------------------------------ faces
    def _build_face(self):
        self._prepare_torch()
        path = ensure_model("GFPGANv1.4")
        if path is None:
            return None
        try:
            from gfpgan import GFPGANer
        except Exception:  # noqa: BLE001
            log.error(
                "FACE_MODEL=%s but gfpgan is not installed. "
                "Install gfpgan + facexlib or set FACE_RESTORE=off.",
                settings.FACE_MODEL,
            )
            return None

        log.info("Loading GFPGAN v1.4 (face restoration)")
        try:
            return GFPGANer(
                model_path=path,
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
                device=self._device,
            )
        except Exception:  # noqa: BLE001
            log.exception(
                "GFPGAN initialisation failed (facexlib weights need one download "
                "from github on first use). Continuing without face restoration."
            )
            return None

    def face_restorer(self):
        with self._lock:
            if self._face is not None:
                self._last_used = time.time()
                return self._face
            if settings.FACE_MODEL == "codeformer":
                log.warning(
                    "FACE_MODEL=codeformer requires the CodeFormer repo; "
                    "using GFPGAN v1.4 with FACE_FIDELITY=%.2f instead.",
                    settings.FACE_FIDELITY,
                )
            try:
                self._face = self._build_face()
            except Exception:  # noqa: BLE001
                log.exception("Face restorer could not be created")
                self._face = None
            self._last_used = time.time()
            return self._face

    def restore_faces(self, image: np.ndarray) -> Optional[np.ndarray]:
        restorer = self.face_restorer()
        if restorer is None:
            return None
        try:
            _, _, restored = restorer.enhance(
                image,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
                weight=settings.FACE_FIDELITY,
            )
        except Exception:  # noqa: BLE001
            log.exception("Face restoration failed on this image")
            return None
        finally:
            self._last_used = time.time()

        if restored is None:
            return None
        if restored.shape[:2] != image.shape[:2]:
            restored = cv2.resize(
                restored, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LANCZOS4
            )
        _free_memory()
        return restored

    # ----------------------------------------------------------- release
    def _release_upsampler(self) -> None:
        if self._upsampler is not None:
            self._upsampler = None
            self._upsampler_name = ""
            _free_memory()

    def _release_face(self) -> None:
        if self._face is not None:
            self._face = None
            _free_memory()

    def unload(self) -> None:
        with self._lock:
            self._release_upsampler()
            self._release_face()

    def maybe_unload(self) -> None:
        if settings.MODEL_IDLE_UNLOAD_SECONDS <= 0:
            return
        if time.time() - self._last_used < settings.MODEL_IDLE_UNLOAD_SECONDS:
            return
        with self._lock:
            if self._upsampler is not None or self._face is not None:
                log.info("Unloading idle models to release RAM")
                self.unload()

    @property
    def loaded(self) -> str:
        parts = []
        if self._upsampler_name:
            parts.append(self._upsampler_name)
        if self._face is not None:
            parts.append("gfpgan")
        return ", ".join(parts) or "none"


hub = ModelHub()

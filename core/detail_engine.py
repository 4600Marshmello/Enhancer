"""
Unified enhancement dispatcher.

Normal modes:
    Existing enhancement engine.

4K / 8K:
    Full-resolution neural super-resolution.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import time
from typing import Optional

import cv2

from core import opencv as ops
from core import super_resolution as sr
from core.base import (
    Engine,
    EnhanceError,
    EnhanceResult,
    MODES,
)
from core.enhancer import get_engine as get_standard_engine
from core.info import settings


log = logging.getLogger(__name__)

_ENGINE: Optional["DetailEngine"] = None


def output_suffix(mode: str) -> str:
    if mode in ("4k", "8k"):
        return ".jpg"

    return ".png"


def _max_output_pixels() -> int:
    default = max(
        int(settings.PROFILE["max_output_pixels"]),
        16_000_000,
    )

    try:
        return max(
            1_000_000,
            int(
                os.getenv(
                    "SR_MAX_OUTPUT_PIXELS",
                    str(default),
                )
            ),
        )

    except ValueError:
        return default


class DetailEngine(Engine):
    name = "detail-engine"

    def __init__(self) -> None:
        self.standard = get_standard_engine()

        self.neural_lock = asyncio.Lock()

        log.info(
            "Detail engine initialized. "
            "4K/8K neural reconstruction enabled."
        )

    async def enhance(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        if mode not in MODES:
            raise EnhanceError(
                f"Unknown mode: {mode}"
            )

        if mode not in ("4k", "8k"):
            return await self.standard.enhance(
                input_path,
                output_path,
                mode,
            )

        # Prevent simultaneous large neural jobs from
        # exhausting memory, even with multiple queue workers.
        async with self.neural_lock:
            return await asyncio.to_thread(
                self._run_super_resolution,
                input_path,
                output_path,
                mode,
            )

    @staticmethod
    def _dimensions(
        width: int,
        height: int,
        mode: str,
    ) -> tuple[int, int]:
        requested = (
            settings.LONG_SIDE_4K
            if mode == "4k"
            else settings.LONG_SIDE_8K
        )

        original_long_side = max(
            width,
            height,
        )

        target_long_side = max(
            original_long_side,
            requested,
        )

        scale = (
            target_long_side / original_long_side
        )

        target_width = max(
            width,
            int(round(width * scale)),
        )

        target_height = max(
            height,
            int(round(height * scale)),
        )

        pixels = (
            target_width * target_height
        )

        maximum = _max_output_pixels()

        if pixels > maximum:
            raise EnhanceError(
                f"The requested {mode.upper()} image requires "
                f"{pixels:,} output pixels. "
                f"The configured maximum is {maximum:,}. "
                "Increase SR_MAX_OUTPUT_PIXELS on a server "
                "with sufficient memory."
            )

        return (
            target_width,
            target_height,
        )

    def _run_super_resolution(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        started = time.perf_counter()

        original = None
        enhanced = None

        try:
            original = ops.read_image(
                input_path
            )

            if original is None or original.size == 0:
                raise EnhanceError(
                    "The uploaded image could not be decoded."
                )

            height, width = original.shape[:2]

            if width * height > settings.MAX_IMAGE_PIXELS:
                raise EnhanceError(
                    "The uploaded photograph exceeds "
                    "the configured image size limit."
                )

            target_width, target_height = (
                self._dimensions(
                    width,
                    height,
                    mode,
                )
            )

            # Classification is used for presentation only.
            # It cannot choose a weaker upscaling method.
            try:
                stats = ops.analyze(original)

                image_type = stats.get(
                    "image_type",
                    stats.get(
                        "type",
                        "landscape",
                    ),
                )

                if int(stats.get("faces", 0)) > 0:
                    image_type = "portrait"

            except Exception:
                log.warning(
                    "Image classification unavailable",
                    exc_info=True,
                )

                image_type = "landscape"

            log.info(
                "Neural job: mode=%s source=%dx%d target=%dx%d",
                mode,
                width,
                height,
                target_width,
                target_height,
            )

            enhanced, metadata = (
                sr.enhance_super_resolution(
                    image=original,
                    target_width=target_width,
                    target_height=target_height,
                )
            )

            original = None

            if enhanced.shape[:2] != (
                target_height,
                target_width,
            ):
                raise EnhanceError(
                    "Neural reconstruction returned "
                    "unexpected image dimensions."
                )

            quality, output_bytes = sr.save_jpeg(
                enhanced,
                output_path,
            )

            elapsed = (
                time.perf_counter() - started
            )

            metadata["jpeg_quality"] = quality
            metadata["output_bytes"] = output_bytes

            note = (
                "Neural super-resolution · "
                "Original-resolution input · "
                f"JPEG Q{quality}"
            )

            requested_long_side = (
                settings.LONG_SIDE_4K
                if mode == "4k"
                else settings.LONG_SIDE_8K
            )

            if max(width, height) >= requested_long_side:
                note += (
                    " · Original dimensions retained"
                )

            if (
                target_width > width * 4
                or target_height > height * 4
            ):
                note += (
                    " · Final scale exceeds native 4x reconstruction"
                )

            log.info(
                "Neural job completed: "
                "mode=%s original=%dx%d output=%dx%d "
                "quality=%d size=%.2fMB elapsed=%.2fs",
                mode,
                width,
                height,
                target_width,
                target_height,
                quality,
                output_bytes / (1024 * 1024),
                elapsed,
            )

            return EnhanceResult(
                output_path=output_path,
                mode=mode,
                image_type=image_type,
                width=target_width,
                height=target_height,
                elapsed=elapsed,
                engine="Real-ESRGAN x4v3 + detail fusion",
                note=note,
                extras=metadata,
            )

        except EnhanceError:
            raise

        except MemoryError as exc:
            log.exception(
                "Memory exhausted during neural reconstruction"
            )

            raise EnhanceError(
                "Insufficient memory for neural enhancement. "
                "Reduce SR_TILE_SIZE or increase server memory."
            ) from exc

        except cv2.error as exc:
            log.exception(
                "Image processing error"
            )

            raise EnhanceError(
                "The neural enhancement result could not be processed."
            ) from exc

        except Exception as exc:
            log.exception(
                "Unexpected neural enhancement failure"
            )

            raise EnhanceError(
                "Neural super-resolution failed. "
                "No interpolation-only result was generated. "
                "Check the application logs."
            ) from exc

        finally:
            original = None
            enhanced = None

            gc.collect()


def get_engine() -> DetailEngine:
    global _ENGINE

    if _ENGINE is None:
        _ENGINE = DetailEngine()

    return _ENGINE

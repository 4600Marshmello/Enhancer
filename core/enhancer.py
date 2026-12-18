"""
Shared image enhancement engine.

Used by the Telegram bot and FastAPI website.

Default behavior:
- Original resolution
- Natural detail enhancement
- Adaptive denoising
- Protected facial texture
- Selective eye enhancement
- Restrained color grading
- Portrait-aware background softening
- Optional face restoration
- Explicit 4K and 8K upscaling
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import time
from typing import Optional

import cv2
import numpy as np

from core import natural
from core import opencv as ops
from core import realesrgan
from core import utils

from core.base import (
    MODES,
    Engine,
    EnhanceError,
    EnhanceResult,
)

from core.info import settings


log = logging.getLogger(__name__)


_engine: Optional["Pipeline"] = None


# ---------------------------------------------------------------------------
# Enhancement pipeline
# ---------------------------------------------------------------------------

class Pipeline(Engine):
    """
    Shared enhancement engine for all application entry points.

    All standard modes preserve the original dimensions.

    Only explicit 4K and 8K requests may increase resolution.
    """

    name = "pipeline"

    def __init__(self) -> None:
        self._neural_checked: Optional[bool] = None

        log.info(
            "Natural enhancement pipeline initialized: "
            "profile=%s engine=%s",
            settings.PROFILE_NAME,
            settings.ENGINE,
        )

    # -----------------------------------------------------------------------
    # Optional neural processing
    # -----------------------------------------------------------------------

    def _neural_ok(self) -> bool:
        if settings.ENGINE == "opencv":
            return False

        if self._neural_checked is not None:
            return self._neural_checked

        try:
            available = bool(realesrgan.torch_available())

        except Exception:
            log.exception(
                "Unable to initialize optional neural stack"
            )
            available = False

        self._neural_checked = available

        if not available:
            log.info(
                "Optional neural stack unavailable. "
                "Using natural OpenCV enhancement."
            )

        return available

    # -----------------------------------------------------------------------
    # Public asynchronous interface
    # -----------------------------------------------------------------------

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

        return await asyncio.to_thread(
            self._run,
            input_path,
            output_path,
            mode,
        )

    # -----------------------------------------------------------------------
    # Output planning
    # -----------------------------------------------------------------------

    @staticmethod
    def _fit_pixel_budget(
        target: int,
        width: int,
        height: int,
    ) -> int:
        """
        Apply profile limits to an upscale request.

        Never reduce the original dimensions.
        """

        current = max(width, height)

        if target <= current:
            return current

        pixel_budget = int(
            settings.PROFILE["max_output_pixels"]
        )

        original_pixels = width * height

        if original_pixels >= pixel_budget:
            return current

        maximum_scale = math.sqrt(
            pixel_budget / original_pixels
        )

        maximum_target = int(
            math.floor(current * maximum_scale)
        )

        result = max(
            current,
            min(target, maximum_target),
        )

        # Account for rounding of the short side.
        while result > current:
            scale = result / current

            new_width = max(
                1,
                int(round(width * scale)),
            )

            new_height = max(
                1,
                int(round(height * scale)),
            )

            if new_width * new_height <= pixel_budget:
                break

            result -= 1

        return result

    def _plan(
        self,
        mode: str,
        analysis: natural.Analysis,
    ) -> dict:
        original = max(
            analysis.width,
            analysis.height,
        )

        plan = {
            "target": original,
            "face": False,
            "engine": "opencv-natural",
            "notes": [],
        }

        # Standard modes retain the exact input dimensions.
        if mode in ("4k", "8k"):
            requested = (
                settings.LONG_SIDE_4K
                if mode == "4k"
                else settings.LONG_SIDE_8K
            )

            profile_limit = int(
                settings.PROFILE["max_long_side"]
            )

            target = max(
                original,
                min(requested, profile_limit),
            )

            target = self._fit_pixel_budget(
                target,
                analysis.width,
                analysis.height,
            )

            plan["target"] = target

            if original >= requested:
                plan["notes"].append(
                    "Original resolution retained."
                )

            elif target < requested:
                plan["notes"].append(
                    f"{mode.upper()} limited to {target}px "
                    f"by resource profile."
                )

        restore_allowed = (
            settings.FACE_RESTORE != "off"
            and (
                bool(settings.PROFILE["face"])
                or settings.FACE_RESTORE == "on"
            )
        )

        # Preserve identity and skin texture by default.
        # Neural face restoration is limited to Face mode or
        # explicitly enabled restoration.
        wants_restore = (
            mode == "face"
            or (
                settings.FACE_RESTORE == "on"
                and mode in ("auto", "4k", "8k")
                and bool(analysis.faces)
            )
        )

        if wants_restore and restore_allowed:
            if self._neural_ok():
                plan["face"] = True

            elif mode == "face":
                plan["notes"].append(
                    "Natural face enhancement used; "
                    "optional restoration is unavailable."
                )

        elif mode == "face" and not restore_allowed:
            plan["notes"].append(
                "Natural face enhancement used."
            )

        return plan

    # -----------------------------------------------------------------------
    # Optional face restoration
    # -----------------------------------------------------------------------

    def _restore_faces(
        self,
        image: np.ndarray,
        analysis: natural.Analysis,
    ) -> np.ndarray | None:
        """
        Apply optional restoration conservatively.

        Restoration is blended only around detected face regions
        to avoid replacing the entire full-resolution image.
        """

        if not analysis.faces:
            return None

        if settings.FACE_BLEND <= 0:
            return None

        try:
            height, width = image.shape[:2]

            maximum_side = int(
                settings.FACE_MAX_SIDE
            )

            if max(height, width) > maximum_side:
                working = ops.resize_long_side(
                    image,
                    maximum_side,
                )
            else:
                working = image

            restored = realesrgan.hub.restore_faces(
                working
            )

            if restored is None:
                return None

            if (
                restored.ndim != 3
                or restored.shape[2] != 3
            ):
                log.warning(
                    "Ignoring invalid face restoration result"
                )
                return None

            if restored.dtype != np.uint8:
                restored = np.clip(
                    restored,
                    0,
                    255,
                ).astype(np.uint8)

            restored_height, restored_width = (
                restored.shape[:2]
            )

            result = image.copy()

            # Conservative maximum to avoid artificial skin.
            blend_strength = min(
                float(settings.FACE_BLEND),
                0.26,
            )

            sx = width / analysis.analysis_width
            sy = height / analysis.analysis_height

            for x, y, fw, fh in analysis.faces:
                left = max(
                    0,
                    int((x - fw * 0.08) * sx),
                )

                top = max(
                    0,
                    int((y - fh * 0.10) * sy),
                )

                right = min(
                    width,
                    int((x + fw * 1.08) * sx),
                )

                bottom = min(
                    height,
                    int((y + fh * 1.12) * sy),
                )

                if right <= left or bottom <= top:
                    continue

                source_left = max(
                    0,
                    int(left * restored_width / width),
                )

                source_top = max(
                    0,
                    int(top * restored_height / height),
                )

                source_right = min(
                    restored_width,
                    int(math.ceil(
                        right * restored_width / width
                    )),
                )

                source_bottom = min(
                    restored_height,
                    int(math.ceil(
                        bottom * restored_height / height
                    )),
                )

                crop = restored[
                    source_top:source_bottom,
                    source_left:source_right,
                ]

                if crop.size == 0:
                    continue

                region_width = right - left
                region_height = bottom - top

                restored_region = cv2.resize(
                    crop,
                    (region_width, region_height),
                    interpolation=cv2.INTER_CUBIC,
                )

                original_region = image[
                    top:bottom,
                    left:right,
                ]

                # Only blend bounded restoration differences.
                # Large changes are more likely to alter identity.
                for row in range(0, region_height, 256):
                    end_row = min(
                        row + 256,
                        region_height,
                    )

                    original_part = original_region[
                        row:end_row
                    ].astype(np.float32)

                    restored_part = restored_region[
                        row:end_row
                    ].astype(np.float32)

                    difference = (
                        restored_part - original_part
                    )

                    difference = np.clip(
                        difference,
                        -24.0,
                        24.0,
                    )

                    xx = (
                        np.arange(
                            region_width,
                            dtype=np.float32,
                        )
                        + 0.5
                        - region_width * 0.5
                    ) / max(
                        1.0,
                        region_width * 0.48,
                    )

                    yy = (
                        np.arange(
                            row,
                            end_row,
                            dtype=np.float32,
                        )
                        + 0.5
                        - region_height * 0.5
                    ) / max(
                        1.0,
                        region_height * 0.48,
                    )

                    distance = (
                        xx[None, :] ** 2
                        + yy[:, None] ** 2
                    )

                    mask = np.clip(
                        (1.0 - distance) / 0.35,
                        0.0,
                        1.0,
                    )

                    mask = (
                        mask
                        * mask
                        * (3.0 - 2.0 * mask)
                    )

                    blended = (
                        original_part
                        + difference
                        * mask[..., None]
                        * blend_strength
                    )

                    result[
                        top + row:top + end_row,
                        left:right,
                    ] = np.clip(
                        np.rint(blended),
                        0,
                        255,
                    ).astype(np.uint8)

            return result

        except Exception:
            log.exception(
                "Face restoration failed. "
                "Keeping the natural enhancement."
            )

            return None

    # -----------------------------------------------------------------------
    # Explicit upscaling
    # -----------------------------------------------------------------------

    @staticmethod
    def _resize_exact(
        image: np.ndarray,
        target: int,
    ) -> np.ndarray:
        height, width = image.shape[:2]

        current = max(height, width)

        if target <= current:
            return image

        scale = float(target) / current

        new_width = max(
            1,
            int(round(width * scale)),
        )

        new_height = max(
            1,
            int(round(height * scale)),
        )

        return cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC,
        )

    def _upscale(
        self,
        image: np.ndarray,
        plan: dict,
        image_type: str,
    ) -> np.ndarray:
        target = int(plan["target"])

        height, width = image.shape[:2]

        current = max(height, width)

        if target <= current:
            return image

        scale = target / current

        output_width = max(
            1,
            int(round(width * scale)),
        )

        output_height = max(
            1,
            int(round(height * scale)),
        )

        output_pixels = output_width * output_height

        if not self._neural_ok():
            result = self._resize_exact(
                image,
                target,
            )

            plan["engine"] += " + bicubic"

            return result

        # Approximate extra memory guard for optional model work.
        required_mb = (
            output_pixels * 3.0 * 6.0
        ) / (1024.0 * 1024.0)

        try:
            available_mb = float(
                utils.available_ram_mb()
            )

        except Exception:
            available_mb = 0.0

        if available_mb < required_mb:
            log.warning(
                "Skipping neural upscale: "
                "estimated %.0f MB required, %.0f MB available",
                required_mb,
                available_mb,
            )

            plan["notes"].append(
                "Standard upscale used to conserve memory."
            )

            plan["engine"] += " + bicubic"

            return self._resize_exact(
                image,
                target,
            )

        try:
            name = realesrgan.pick_upscaler(
                image_type
            )

            result = realesrgan.hub.upscale(
                image,
                name,
                target,
            )

            if (
                result is not None
                and result.ndim == 3
                and result.shape[2] == 3
            ):
                if result.dtype != np.uint8:
                    result = np.clip(
                        result,
                        0,
                        255,
                    ).astype(np.uint8)

                if result.shape[:2] != (
                    output_height,
                    output_width,
                ):
                    interpolation = (
                        cv2.INTER_AREA
                        if result.shape[0] > output_height
                        else cv2.INTER_CUBIC
                    )

                    result = cv2.resize(
                        result,
                        (output_width, output_height),
                        interpolation=interpolation,
                    )

                plan["engine"] += (
                    f" + realesrgan ({name})"
                )

                return result

        except Exception:
            log.exception(
                "Optional neural upscaling failed. "
                "Using standard interpolation."
            )

        plan["notes"].append(
            "Standard upscale used."
        )

        plan["engine"] += " + bicubic"

        return self._resize_exact(
            image,
            target,
        )

    # -----------------------------------------------------------------------
    # Main processing
    # -----------------------------------------------------------------------

    def _run(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        started = time.perf_counter()

        image = None
        work = None
        restored = None

        try:
            image = ops.read_image(input_path)

            if image is None or image.size == 0:
                raise EnhanceError(
                    "The uploaded image could not be decoded."
                )

            height, width = image.shape[:2]

            pixels = width * height

            if pixels > settings.MAX_IMAGE_PIXELS:
                raise EnhanceError(
                    "The uploaded image exceeds the "
                    "maximum supported pixel count."
                )

            analysis = natural.analyze(
                image,
                mode=mode,
            )

            plan = self._plan(
                mode,
                analysis,
            )

            log.info(
                "Enhancement started: "
                "mode=%s type=%s original=%dx%d "
                "target=%d faces=%d eyes=%d noise=%.2f",
                mode,
                analysis.image_type,
                width,
                height,
                plan["target"],
                len(analysis.faces),
                len(analysis.eyes),
                analysis.noise,
            )

            # Natural enhancement always runs at original resolution.
            work = natural.enhance(
                image,
                analysis,
                mode=mode,
            )

            if work.shape[:2] != (height, width):
                raise EnhanceError(
                    "Unexpected resolution change during enhancement."
                )

            # Release original frame before optional model work.
            image = None

            if plan["face"]:
                restored = self._restore_faces(
                    work,
                    analysis,
                )

                if restored is not None:
                    work = restored
                    restored = None

                    plan["engine"] += (
                        " + subtle face restoration"
                    )

                elif mode == "face":
                    plan["notes"].append(
                        "Natural facial detail retained."
                    )

            if mode in ("4k", "8k"):
                work = self._upscale(
                    work,
                    plan,
                    analysis.image_type,
                )

            output_height, output_width = work.shape[:2]

            if mode not in ("4k", "8k"):
                if (
                    output_width != width
                    or output_height != height
                ):
                    raise EnhanceError(
                        "Original resolution could not be preserved."
                    )

            ops.write_image(
                output_path,
                work,
            )

            elapsed = (
                time.perf_counter() - started
            )

            note = " ".join(
                dict.fromkeys(plan["notes"])
            )

            log.info(
                "Enhancement completed: "
                "mode=%s type=%s output=%dx%d "
                "engine=%s elapsed=%.2fs",
                mode,
                analysis.image_type,
                output_width,
                output_height,
                plan["engine"],
                elapsed,
            )

            return EnhanceResult(
                output_path=output_path,
                mode=mode,
                image_type=analysis.image_type,
                width=output_width,
                height=output_height,
                elapsed=elapsed,
                engine=plan["engine"],
                note=note,
                extras={
                    "faces": len(analysis.faces),
                    "eyes": len(analysis.eyes),
                    "noise": round(analysis.noise, 2),
                    "original_width": width,
                    "original_height": height,
                    "background_softened": (
                        analysis.background is not None
                        and mode not in ("colour", "denoise")
                    ),
                },
            )

        except EnhanceError:
            raise

        except MemoryError as exc:
            log.exception(
                "Insufficient memory during enhancement"
            )

            raise EnhanceError(
                "There is not enough available memory "
                "to process this image."
            ) from exc

        except cv2.error as exc:
            log.exception(
                "OpenCV image processing failed"
            )

            raise EnhanceError(
                "The image could not be processed. "
                "Please try another image."
            ) from exc

        except Exception as exc:
            log.exception(
                "Unexpected image enhancement failure"
            )

            raise EnhanceError(
                "Image enhancement failed. "
                "Please try again."
            ) from exc

        finally:
            image = None
            work = None
            restored = None

            gc.collect()


# ---------------------------------------------------------------------------
# Shared engine instance
# ---------------------------------------------------------------------------

def get_engine() -> Pipeline:
    """
    Return the existing shared enhancement engine instance.
    """

    global _engine

    if _engine is None:
        _engine = Pipeline()

        log.info(
            "Enhancement engine ready: %s",
            settings.summary(),
        )

    return _engine

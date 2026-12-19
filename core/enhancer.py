"""
Shared texture-first image enhancement pipeline.

Used by the Telegram bot and FastAPI website.

Features:
- Original-resolution texture enhancement
- Adaptive detail reconstruction
- Original colour preservation
- Optional conservative face restoration
- Source-anchored neural super-resolution
- Resource-aware 4K and 8K processing
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import threading
import time

from typing import Optional

import cv2
import numpy as np

from core import detail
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

# Prevent simultaneous inference using the shared model objects.
_model_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline(Engine):
    """
    Texture-first enhancement engine.

    Standard enhancement modes retain original dimensions.

    Explicit 4K and 8K modes allow upscaling within the
    active resource profile.
    """

    name = "pipeline"

    def __init__(self) -> None:
        self._neural_checked: Optional[bool] = None

        log.info(
            "Texture-first pipeline initialized: "
            "profile=%s engine=%s",
            settings.PROFILE_NAME,
            settings.ENGINE,
        )

    # -----------------------------------------------------------------------
    # Neural availability
    # -----------------------------------------------------------------------

    def _neural_ok(self) -> bool:
        if settings.ENGINE == "opencv":
            return False

        if self._neural_checked is not None:
            return self._neural_checked

        try:
            available = bool(
                realesrgan.torch_available()
            )

        except Exception:
            log.exception(
                "Optional neural stack initialization failed."
            )
            available = False

        self._neural_checked = available

        if not available:
            log.info(
                "Using OpenCV texture enhancement."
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
    # Resource planning
    # -----------------------------------------------------------------------

    @staticmethod
    def _fit_pixel_budget(
        target: int,
        width: int,
        height: int,
    ) -> int:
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
            math.floor(
                current * maximum_scale
            )
        )

        result = max(
            current,
            min(target, maximum_target),
        )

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

            if (
                new_width * new_height
                <= pixel_budget
            ):
                break

            result -= 1

        return result

    @staticmethod
    def _available_memory() -> float:
        try:
            return max(
                0.0,
                float(utils.available_ram_mb()),
            )

        except Exception:
            log.exception(
                "Could not determine available RAM."
            )
            return 0.0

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
            "engine": "opencv-texture-v3",
            "notes": [],
            "neural_detail": False,
            "face_restored": False,
            "upscaled": False,
        }

        if mode == "colour":
            plan["engine"] = "natural-colour"

        elif mode == "denoise":
            plan["engine"] = "natural-denoise"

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
                    f"{mode.upper()} limited to "
                    f"{target}px by resource profile."
                )

        restore_allowed = (
            settings.FACE_RESTORE != "off"
            and (
                bool(settings.PROFILE["face"])
                or settings.FACE_RESTORE == "on"
            )
        )

        wants_restore = (
            mode == "face"
            or (
                settings.FACE_RESTORE == "on"
                and mode in ("auto", "4k", "8k")
            )
        )

        if (
            wants_restore
            and restore_allowed
            and analysis.faces
        ):
            if self._neural_ok():
                plan["face"] = True

            elif mode == "face":
                plan["notes"].append(
                    "Natural facial detail used; "
                    "neural restoration unavailable."
                )

        elif mode == "face":
            if not analysis.faces:
                plan["notes"].append(
                    "No face detected. "
                    "Natural enhancement used."
                )

            else:
                plan["notes"].append(
                    "Natural facial detail enhancement used."
                )

        return plan

    # -----------------------------------------------------------------------
    # Conservative facial restoration
    # -----------------------------------------------------------------------

    def _restore_faces(
        self,
        image: np.ndarray,
        analysis: natural.Analysis,
    ) -> Optional[np.ndarray]:
        """
        Transfer bounded facial luminance changes.

        Preserve original colour and avoid replacing the
        complete original face with the neural result.
        """

        if not analysis.faces:
            return None

        if settings.FACE_BLEND <= 0:
            return None

        try:
            height, width = image.shape[:2]

            max_side = max(
                64,
                int(settings.FACE_MAX_SIDE),
            )

            if max(height, width) > max_side:
                working = ops.resize_long_side(
                    image,
                    max_side,
                )

            else:
                working = image

            with _model_lock:
                restored = realesrgan.hub.restore_faces(
                    working
                )

            if restored is None:
                return None

            if (
                restored.ndim != 3
                or restored.shape[2] != 3
            ):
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

            blend_strength = float(
                np.clip(
                    settings.FACE_BLEND,
                    0.0,
                    0.20,
                )
            )

            sx = (
                width
                / max(1, analysis.analysis_width)
            )

            sy = (
                height
                / max(1, analysis.analysis_height)
            )

            applied = False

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

                xx = np.linspace(
                    -1.0,
                    1.0,
                    region_width,
                    dtype=np.float32,
                )

                yy = np.linspace(
                    -1.0,
                    1.0,
                    region_height,
                    dtype=np.float32,
                )

                for row in range(
                    0,
                    region_height,
                    192,
                ):
                    end_row = min(
                        row + 192,
                        region_height,
                    )

                    original_part = original_region[
                        row:end_row
                    ]

                    restored_part = restored_region[
                        row:end_row
                    ]

                    original_y = cv2.cvtColor(
                        original_part,
                        cv2.COLOR_BGR2GRAY,
                    ).astype(np.float32)

                    restored_y = cv2.cvtColor(
                        restored_part,
                        cv2.COLOR_BGR2GRAY,
                    ).astype(np.float32)

                    difference = (
                        restored_y - original_y
                    )

                    # Reject large identity-changing differences.
                    reliability = (
                        1.0
                        - detail._smoothstep(
                            12.0,
                            42.0,
                            np.abs(difference),
                        )
                    )

                    difference = np.clip(
                        difference,
                        -16.0,
                        16.0,
                    )

                    distance = (
                        xx[None, :] ** 2
                        + yy[row:end_row, None] ** 2
                    )

                    mask = np.clip(
                        (1.0 - distance) / 0.38,
                        0.0,
                        1.0,
                    )

                    mask = (
                        mask
                        * mask
                        * (3.0 - 2.0 * mask)
                    )

                    delta = (
                        difference
                        * reliability
                        * mask
                        * blend_strength
                    )

                    result[
                        top + row:top + end_row,
                        left:right,
                    ] = detail._apply_luminance_delta(
                        original_part,
                        delta,
                    )

                    applied = True

                del restored_region

            if not applied:
                return None

            return result

        except Exception:
            log.exception(
                "Face restoration failed. "
                "Keeping original facial texture."
            )
            return None

    # -----------------------------------------------------------------------
    # Resize helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _output_size(
        image: np.ndarray,
        target: int,
    ) -> tuple[int, int]:
        height, width = image.shape[:2]

        current = max(height, width)

        if target <= current:
            return width, height

        scale = target / current

        new_width = max(
            1,
            int(round(width * scale)),
        )

        new_height = max(
            1,
            int(round(height * scale)),
        )

        return new_width, new_height

    @staticmethod
    def _resize_exact(
        image: np.ndarray,
        target: int,
    ) -> np.ndarray:
        width, height = Pipeline._output_size(
            image,
            target,
        )

        if image.shape[:2] == (height, width):
            return image

        return cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_LANCZOS4,
        )

    @staticmethod
    def _normalize_neural_output(
        image: np.ndarray,
        width: int,
        height: int,
    ) -> Optional[np.ndarray]:
        if image is None:
            return None

        if (
            image.ndim != 3
            or image.shape[2] != 3
        ):
            return None

        if image.dtype != np.uint8:
            image = np.clip(
                image,
                0,
                255,
            ).astype(np.uint8)

        if image.shape[:2] != (height, width):
            interpolation = (
                cv2.INTER_AREA
                if (
                    image.shape[0] > height
                    or image.shape[1] > width
                )
                else cv2.INTER_LANCZOS4
            )

            image = cv2.resize(
                image,
                (width, height),
                interpolation=interpolation,
            )

        return image

    # -----------------------------------------------------------------------
    # Neural super-resolution
    # -----------------------------------------------------------------------

    def _neural_upscale(
        self,
        image: np.ndarray,
        target: int,
        image_type: str,
        output_width: int,
        output_height: int,
        plan: dict,
    ) -> Optional[np.ndarray]:
        if not self._neural_ok():
            return None

        input_pixels = (
            image.shape[0] * image.shape[1]
        )

        model_pixels = min(
            input_pixels,
            int(
                settings.PROFILE[
                    "model_max_input_pixels"
                ]
            ),
        )

        output_pixels = (
            output_width * output_height
        )

        # The existing neural backend runs a native 4x model
        # before resizing to the requested output dimensions.
        raw_neural_pixels = model_pixels * 16

        estimated_bytes = (
            raw_neural_pixels * 18
            + output_pixels * 12
        )

        required_mb = (
            estimated_bytes / (1024.0 * 1024.0)
            + 256.0
        )

        available_mb = self._available_memory()

        if available_mb < required_mb:
            log.warning(
                "Skipping neural upscale: "
                "estimated %.0f MB needed, "
                "%.0f MB available",
                required_mb,
                available_mb,
            )

            plan["notes"].append(
                "Neural reconstruction skipped "
                "to conserve memory."
            )

            return None

        try:
            name = realesrgan.pick_upscaler(
                image_type
            )

            with _model_lock:
                result = realesrgan.hub.upscale(
                    image,
                    name,
                    target,
                )

            result = self._normalize_neural_output(
                result,
                output_width,
                output_height,
            )

            if result is None:
                return None

            plan["engine"] += (
                f" + realesrgan ({name})"
            )

            return result

        except Exception:
            log.exception(
                "Neural reconstruction failed. "
                "Using texture-preserving interpolation."
            )

            plan["notes"].append(
                "Neural reconstruction unavailable."
            )

            return None

    # -----------------------------------------------------------------------
    # Upscale and source-anchored fusion
    # -----------------------------------------------------------------------

    def _upscale(
        self,
        image: np.ndarray,
        plan: dict,
        image_type: str,
        noise: float = 0.0,
    ) -> np.ndarray:
        target = int(plan["target"])

        height, width = image.shape[:2]

        if target <= max(height, width):
            return image

        output_width, output_height = (
            self._output_size(
                image,
                target,
            )
        )

        output_pixels = (
            output_width * output_height
        )

        neural = self._neural_upscale(
            image=image,
            target=target,
            image_type=image_type,
            output_width=output_width,
            output_height=output_height,
            plan=plan,
        )

        # Always create an independent reference from the
        # original-resolution enhanced image.
        reference = self._resize_exact(
            image,
            target,
        )

        plan["upscaled"] = True

        available_mb = self._available_memory()

        # Fusion requires another uint8 output image and
        # temporary tile buffers.
        fusion_required_mb = (
            output_pixels * 3
            / (1024.0 * 1024.0)
            + 64.0
        )

        if available_mb < fusion_required_mb:
            log.warning(
                "Skipping final detail fusion "
                "because of low available memory."
            )

            plan["notes"].append(
                "Final refinement limited by available memory."
            )

            plan["engine"] += " + lanczos"

            del neural

            return reference

        try:
            result = detail.fuse_upscale(
                reference=reference,
                neural=neural,
                image_type=image_type,
                noise=noise,
            )

            if neural is not None:
                plan["engine"] += (
                    " + source-anchored fusion"
                )

                plan["neural_detail"] = True

            else:
                plan["engine"] += (
                    " + lanczos-detail"
                )

                plan["notes"].append(
                    "Texture-preserving interpolation used."
                )

            return result

        except (MemoryError, cv2.error):
            log.exception(
                "Final refinement failed. "
                "Returning resized source reference."
            )

            plan["engine"] += " + lanczos"

            plan["notes"].append(
                "Final refinement skipped."
            )

            return reference

        finally:
            neural = None

    # -----------------------------------------------------------------------
    # Main enhancement workflow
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
            if mode not in MODES:
                raise EnhanceError(
                    f"Unknown mode: {mode}"
                )

            image = ops.read_image(input_path)

            if image is None or image.size == 0:
                raise EnhanceError(
                    "The uploaded image could not be decoded."
                )

            height, width = image.shape[:2]

            if width * height > settings.MAX_IMAGE_PIXELS:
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
                "Texture enhancement started: "
                "mode=%s type=%s size=%dx%d "
                "target=%d faces=%d eyes=%d "
                "noise=%.2f sharpness=%.2f",
                mode,
                analysis.image_type,
                width,
                height,
                plan["target"],
                len(analysis.faces),
                len(analysis.eyes),
                analysis.noise,
                analysis.sharpness,
            )

            # Stage 1:
            # Preserve and refine detail at native resolution.
            work = detail.enhance(
                image,
                analysis,
                mode=mode,
            )

            if work.shape[:2] != (height, width):
                raise EnhanceError(
                    "Unexpected resolution change "
                    "during detail processing."
                )

            # Original-resolution information is now contained
            # in work. Release the decoded frame.
            image = None

            # Stage 2:
            # Optional restrained facial restoration.
            if plan["face"]:
                restored = self._restore_faces(
                    work,
                    analysis,
                )

                if restored is not None:
                    work = restored
                    restored = None

                    plan["face_restored"] = True

                    plan["engine"] += (
                        " + protected face restoration"
                    )

                elif mode == "face":
                    plan["notes"].append(
                        "Original facial texture retained."
                    )

            # Stage 3:
            # Explicit super-resolution only.
            if mode in ("4k", "8k"):
                work = self._upscale(
                    image=work,
                    plan=plan,
                    image_type=analysis.image_type,
                    noise=float(analysis.noise),
                )

            output_height, output_width = (
                work.shape[:2]
            )

            if mode not in ("4k", "8k"):
                if (
                    output_width != width
                    or output_height != height
                ):
                    raise EnhanceError(
                        "Original resolution could not be preserved."
                    )

            if (
                work.dtype != np.uint8
                or work.ndim != 3
                or work.shape[2] != 3
            ):
                raise EnhanceError(
                    "Invalid enhancement output."
                )

            # Stage 4:
            # Save using the existing image writer.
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
                "Texture enhancement completed: "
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
                    "noise": round(
                        float(analysis.noise),
                        2,
                    ),
                    "original_width": width,
                    "original_height": height,
                    "background_softened": False,
                    "texture_enhanced": (
                        mode not in ("colour", "denoise")
                    ),
                    "neural_detail": plan[
                        "neural_detail"
                    ],
                    "face_restored": plan[
                        "face_restored"
                    ],
                    "upscaled": plan["upscaled"],
                    "colour_preserved": (
                        mode not in ("colour", "denoise")
                    ),
                    "pipeline_version": "3.0-texture",
                },
            )

        except EnhanceError:
            raise

        except MemoryError as exc:
            log.exception(
                "Insufficient memory during enhancement."
            )

            raise EnhanceError(
                "There is not enough available memory "
                "to process this image."
            ) from exc

        except cv2.error as exc:
            log.exception(
                "OpenCV processing failure."
            )

            raise EnhanceError(
                "The image could not be processed. "
                "Please try another image."
            ) from exc

        except Exception as exc:
            log.exception(
                "Unexpected enhancement failure."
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
# Shared pipeline instance
# ---------------------------------------------------------------------------

def get_engine() -> Pipeline:
    global _engine

    if _engine is None:
        _engine = Pipeline()

        log.info(
            "Texture enhancement engine ready: %s",
            settings.summary(),
        )

    return _engine

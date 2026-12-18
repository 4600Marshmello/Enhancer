"""
Unified enhancement dispatcher.

Normal modes:
    Existing enhancement pipeline.

4K / 8K:
    Verified, resource-aware photographic reconstruction.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import time

from typing import Optional

import cv2

from PIL import Image, JpegImagePlugin

from core import opencv as ops
from core import super_resolution as sr

from core.base import (
    Engine,
    EnhanceError,
    EnhanceResult,
    MODES,
)

from core.enhancer import (
    get_engine as get_standard_engine,
)

from core.info import settings


log = logging.getLogger(__name__)

_ENGINE: Optional["DetailEngine"] = None

TARGETS = {
    "4k": 3840,
    "8k": 7680,
}


def output_suffix(mode: str) -> str:
    if mode in TARGETS:
        return ".jpg"

    return ".png"


class DetailEngine(Engine):
    name = "verified-detail-engine"

    def __init__(self) -> None:
        self.standard = get_standard_engine()

        self.neural_lock = asyncio.Lock()

        log.info(
            "DETAIL_ENGINE_READY engine=%s "
            "jpeg_quality=%d sampling=4:4:4",
            sr.ENGINE,
            sr.JPEG_QUALITY,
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

        if mode not in TARGETS:
            return await self.standard.enhance(
                input_path,
                output_path,
                mode,
            )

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
        if width < 1 or height < 1:
            raise EnhanceError(
                "Invalid original dimensions."
            )

        target = TARGETS[mode]

        if width >= height:
            target_width = target

            target_height = max(
                1,
                round(
                    height * target / width
                ),
            )

        else:
            target_height = target

            target_width = max(
                1,
                round(
                    width * target / height
                ),
            )

        if max(
            target_width,
            target_height,
        ) != target:
            raise EnhanceError(
                "Target resolution calculation failed."
            )

        if (
            target_width * target_height
            > sr.MAX_OUTPUT_PIXELS
        ):
            raise EnhanceError(
                f"This {mode.upper()} image requires "
                f"{target_width * target_height:,} pixels. "
                "The available server cannot safely process "
                "that resolution. No reduced result was generated."
            )

        return (
            target_width,
            target_height,
        )

    @staticmethod
    def _preflight(
        input_path: str,
        mode: str,
    ) -> None:
        try:
            with Image.open(input_path) as source:
                width, height = source.size

        except Exception as exc:
            raise EnhanceError(
                "Unable to inspect the original image."
            ) from exc

        if (
            width * height
            > settings.MAX_IMAGE_PIXELS
        ):
            raise EnhanceError(
                "The uploaded image exceeds the configured "
                "maximum image size."
            )

        if (
            width * height
            > sr.MAX_INPUT_PIXELS
        ):
            raise EnhanceError(
                "The original exceeds this server's safe "
                "native-resolution processing limit."
            )

        target_width, target_height = (
            DetailEngine._dimensions(
                width,
                height,
                mode,
            )
        )

        sr.check_budget(
            width,
            height,
            target_width,
            target_height,
        )

    @staticmethod
    def _verify_encoded(
        output_path: str,
        target_width: int,
        target_height: int,
        metadata: dict,
    ) -> dict:
        try:
            with Image.open(output_path) as image:
                if image.size != (
                    target_width,
                    target_height,
                ):
                    raise EnhanceError(
                        "Saved dimensions do not match the "
                        "promised resolution."
                    )

                if image.format != "JPEG":
                    raise EnhanceError(
                        "The output format is not JPEG."
                    )

                if JpegImagePlugin.get_sampling(image) != 0:
                    raise EnhanceError(
                        "JPEG verification failed: "
                        "expected 4:4:4 chroma."
                    )

                image.verify()

        except EnhanceError:
            raise

        except Exception as exc:
            raise EnhanceError(
                "The saved image failed verification."
            ) from exc

        decoded = cv2.imread(
            output_path,
            cv2.IMREAD_COLOR,
        )

        if decoded is None:
            raise EnhanceError(
                "The JPEG could not be decoded after saving."
            )

        try:
            if decoded.shape[:2] != (
                target_height,
                target_width,
            ):
                raise EnhanceError(
                    "The decoded JPEG has unexpected dimensions."
                )

            metrics = sr.quality_metrics(
                decoded,
                metadata["original_shape"],
                metadata["face_regions"],
                metadata["texture_regions"],
            )

            sr.log_metrics(
                "final_decoded_jpeg",
                metrics,
            )

            colour_passed = sr.colour_ok(
                metrics,
                metadata["original_metrics"],
            )

            detail_passed = sr.sharpness_ok(
                metrics,
                metadata["baseline_metrics"],
            )

            log.info(
                "FINAL_JPEG_GATE detail=%s "
                "colour=%s width=%d height=%d",
                detail_passed,
                colour_passed,
                target_width,
                target_height,
            )

            if not colour_passed:
                raise EnhanceError(
                    "The final encoded photograph exceeded "
                    "the permitted color or contrast difference."
                )

            if not detail_passed:
                raise EnhanceError(
                    "The saved JPEG is softer than the "
                    "Lanczos reference. The result was rejected "
                    "rather than delivered at reduced quality."
                )

            return metrics

        finally:
            del decoded

    def _run_super_resolution(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        started = time.perf_counter()

        original = None
        enhanced = None

        completed = False

        try:
            self._preflight(
                input_path,
                mode,
            )

            original = ops.read_image(
                input_path
            )

            if original is None or not original.size:
                raise EnhanceError(
                    "The uploaded image could not be decoded."
                )

            height, width = original.shape[:2]

            target_width, target_height = (
                self._dimensions(
                    width,
                    height,
                    mode,
                )
            )

            log.info(
                "SR_JOB_STARTED mode=%s "
                "source=%dx%d target=%dx%d "
                "source_bytes=%d "
                "available_memory=%.1fMB",
                mode,
                width,
                height,
                target_width,
                target_height,
                os.path.getsize(input_path),
                sr.available_memory_mb(),
            )

            enhanced, metadata = (
                sr.enhance_super_resolution(
                    image=original,
                    target_width=target_width,
                    target_height=target_height,
                )
            )

            if enhanced.shape[:2] != (
                target_height,
                target_width,
            ):
                raise EnhanceError(
                    "The reconstructed image has "
                    "unexpected dimensions."
                )

            original = None

            gc.collect()

            quality, size = sr.save_jpeg(
                enhanced,
                output_path,
            )

            enhanced = None

            gc.collect()

            encoded_metrics = self._verify_encoded(
                output_path,
                target_width,
                target_height,
                metadata,
            )

            elapsed = (
                time.perf_counter() - started
            )

            selected_engine = metadata["engine"]

            if selected_engine == "onnx":
                engine_name = (
                    "Real-ESRGAN ONNX + protected detail"
                )

                description = (
                    "Neural super-resolution"
                )

            else:
                engine_name = (
                    "OpenCV adaptive detail + Lanczos"
                )

                description = (
                    "Memory-safe OpenCV enhancement"
                )

            if metadata["faces"] > 0:
                image_type = "portrait"
            else:
                image_type = "landscape"

            note = (
                f"{description} · JPEG Q{quality} "
                "· 4:4:4 · Quality verified"
            )

            if metadata["restored_faces"]:
                note += (
                    " · Selective face restoration"
                )

            if (
                target_width > width * 4
                or target_height > height * 4
            ):
                note += (
                    " · Final scale exceeds native 4×"
                )

            extras = {
                "original_width": width,
                "original_height": height,
                "target_width": target_width,
                "target_height": target_height,
                "output_bytes": size,
                "jpeg_quality": quality,
                "chroma": "4:4:4",
                "neural": metadata["neural"],
                "engine": selected_engine,
                "faces": metadata["faces"],
                "restored_faces": metadata["restored_faces"],
                "noise": metadata["noise"],
                "detail_strength": metadata["strength"],
                "quality_attempt": metadata["attempt"],
                "quality_verified": True,
                "original_metrics": metadata["original_metrics"],
                "reference_metrics": metadata["baseline_metrics"],
                "final_metrics": encoded_metrics,
            }

            log.info(
                "SR_JOB_COMPLETED mode=%s "
                "engine=%s output=%dx%d "
                "quality=%d bytes=%d "
                "elapsed=%.2fs free_memory=%.1fMB",
                mode,
                selected_engine,
                target_width,
                target_height,
                quality,
                size,
                elapsed,
                sr.available_memory_mb(),
            )

            completed = True

            return EnhanceResult(
                output_path=output_path,
                mode=mode,
                image_type=image_type,
                width=target_width,
                height=target_height,
                elapsed=elapsed,
                engine=engine_name,
                note=note,
                extras=extras,
            )

        except EnhanceError:
            raise

        except MemoryError as exc:
            log.exception(
                "SR_MEMORY_EXHAUSTED"
            )

            raise EnhanceError(
                "The server ran out of available image "
                "processing memory. Please submit a smaller "
                "original or try again later."
            ) from exc

        except cv2.error as exc:
            log.exception(
                "SR_OPENCV_FAILURE"
            )

            raise EnhanceError(
                "The image processing operation failed. "
                "Please try another photograph."
            ) from exc

        except Exception as exc:
            log.exception(
                "SR_UNEXPECTED_FAILURE"
            )

            raise EnhanceError(
                "The high-resolution enhancement failed. "
                "No unverified output was delivered."
            ) from exc

        finally:
            original = None
            enhanced = None

            if not completed:
                for path in (
                    output_path,
                    output_path + ".part",
                ):
                    try:
                        if os.path.isfile(path):
                            os.remove(path)

                    except OSError:
                        log.warning(
                            "OUTPUT_CLEANUP_FAILED path=%s",
                            path,
                        )

            gc.collect()


def get_engine() -> DetailEngine:
    global _ENGINE

    if _ENGINE is None:
        _ENGINE = DetailEngine()

    return _ENGINE

"""
Unified enhancement dispatcher.

Standard modes:
    Existing repository enhancement backend.

4K and 8K:
    Mandatory neural super-resolution.
    Native JPEG deblocking.
    Frequency-separated detail reconstruction.
    Fixed JPEG Q97, 4:4:4.
    Independent Lanczos-relative quality verification.
"""

from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
import time

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from PIL import Image, ImageCms, JpegImagePlugin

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
    name = "verified-neural-detail-engine"

    def __init__(self) -> None:
        self.standard = get_standard_engine()

        self.neural_lock = asyncio.Lock()

        log.info(
            "DETAIL_ENGINE_READY backend=%s "
            "quality=%d chroma=4:4:4 "
            "minimum_edge_gain=%.3f "
            "minimum_acutance_gain=%.3f",
            sr.ENGINE,
            sr.JPEG_QUALITY,
            sr.MIN_EDGE_GAIN,
            sr.MIN_ACUTANCE_GAIN,
        )

    # ========================================================
    # Public dispatcher
    # ========================================================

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
            task = asyncio.create_task(
                asyncio.to_thread(
                    self._run_super_resolution,
                    input_path,
                    output_path,
                    mode,
                )
            )

            try:
                return await asyncio.shield(task)

            except asyncio.CancelledError:
                # Do not release the lock while the background
                # inference thread is still writing its result.
                try:
                    await task

                except Exception:
                    pass

                raise

    # ========================================================
    # Exact output dimensions
    # ========================================================

    @staticmethod
    def _dimensions(
        width: int,
        height: int,
        mode: str,
    ) -> tuple[int, int]:
        if width < 1 or height < 1:
            raise EnhanceError(
                "Invalid original image dimensions."
            )

        if mode not in TARGETS:
            raise EnhanceError(
                "Invalid high-resolution mode."
            )

        target = TARGETS[mode]

        if width >= height:
            target_width = target

            target_height = max(
                1,
                round(height * target / width),
            )

        else:
            target_height = target

            target_width = max(
                1,
                round(width * target / height),
            )

        if max(
            target_width,
            target_height,
        ) != target:
            raise EnhanceError(
                "The requested output dimensions "
                "could not be calculated."
            )

        if (
            target_width * target_height
            > sr.MAX_OUTPUT_PIXELS
        ):
            raise EnhanceError(
                f"This {mode.upper()} photograph requires "
                f"{target_width * target_height:,} pixels. "
                "The server's configured output limit "
                "does not permit that resolution."
            )

        return (
            target_width,
            target_height,
        )

    # ========================================================
    # Input inspection
    # ========================================================

    @staticmethod
    def _preflight(
        input_path: str,
        mode: str,
    ) -> dict:
        path = Path(input_path)

        if not path.is_file():
            raise EnhanceError(
                "The original photograph could not be found."
            )

        if path.stat().st_size < 1:
            raise EnhanceError(
                "The uploaded photograph is empty."
            )

        if path.stat().st_size > settings.MAX_IMAGE_BYTES:
            raise EnhanceError(
                "The uploaded image exceeds the configured "
                "maximum file size."
            )

        try:
            with Image.open(path) as source:
                native_width, native_height = source.size

                image_format = (
                    source.format or ""
                ).upper()

                try:
                    orientation = int(
                        source.getexif().get(
                            274,
                            1,
                        )
                    )

                except (ValueError, TypeError):
                    orientation = 1

                if orientation not in range(1, 9):
                    orientation = 1

        except Exception as exc:
            raise EnhanceError(
                "Unable to inspect the original photograph."
            ) from exc

        if native_width * native_height > (
            settings.MAX_IMAGE_PIXELS
        ):
            raise EnhanceError(
                "The photograph exceeds the configured "
                "maximum image size."
            )

        if native_width * native_height > (
            sr.MAX_INPUT_PIXELS
        ):
            raise EnhanceError(
                "The photograph exceeds the server's "
                "native-resolution processing limit."
            )

        if min(native_width, native_height) < 32:
            raise EnhanceError(
                "The photograph is too small for reliable "
                "neural detail reconstruction."
            )

        if orientation in (5, 6, 7, 8):
            width = native_height

            height = native_width

        else:
            width = native_width

            height = native_height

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

        return {
            "native_width": native_width,
            "native_height": native_height,
            "width": width,
            "height": height,
            "target_width": target_width,
            "target_height": target_height,
            "orientation": orientation,
            "is_jpeg": image_format in (
                "JPEG",
                "MPO",
            ),
            "format": image_format,
        }

    # ========================================================
    # Colour-managed source decoding
    # ========================================================

    @staticmethod
    def _read_original(
        input_path: str,
    ) -> np.ndarray:
        """
        Decode without automatically applying EXIF orientation.

        Native JPEG block correction must operate before any
        rotation or horizontal/vertical mirroring.
        """

        try:
            with Image.open(input_path) as source:
                source.load()

                profile = source.info.get(
                    "icc_profile"
                )

                if (
                    source.mode in ("RGBA", "LA")
                    or (
                        source.mode == "P"
                        and "transparency" in source.info
                    )
                ):
                    rgba = source.convert("RGBA")

                    background = Image.new(
                        "RGBA",
                        rgba.size,
                        (255, 255, 255, 255),
                    )

                    background.alpha_composite(rgba)

                    working = background.convert("RGB")

                else:
                    working = source

                if profile:
                    try:
                        input_profile = (
                            ImageCms.ImageCmsProfile(
                                io.BytesIO(profile)
                            )
                        )

                        output_profile = (
                            ImageCms.createProfile(
                                "sRGB"
                            )
                        )

                        rgb = ImageCms.profileToProfile(
                            working,
                            input_profile,
                            output_profile,
                            outputMode="RGB",
                        )

                    except Exception as exc:
                        log.warning(
                            "SOURCE_ICC_CONVERSION_FAILED: %s",
                            exc,
                        )

                        rgb = working.convert("RGB")

                else:
                    rgb = working.convert("RGB")

                pixels = np.asarray(
                    rgb,
                    dtype=np.uint8,
                )

                bgr = cv2.cvtColor(
                    pixels,
                    cv2.COLOR_RGB2BGR,
                )

        except Exception as exc:
            raise EnhanceError(
                "The original photograph could not be decoded."
            ) from exc

        if bgr is None or bgr.size == 0:
            raise EnhanceError(
                "The original photograph contains no pixels."
            )

        return bgr

    # ========================================================
    # JPEG validation
    # ========================================================

    @staticmethod
    def _verify_encoded(
        output_path: str,
        target_width: int,
        target_height: int,
        metadata: dict,
    ) -> dict:
        try:
            with Image.open(output_path) as image:
                if image.format != "JPEG":
                    raise EnhanceError(
                        "The final output is not JPEG."
                    )

                if image.size != (
                    target_width,
                    target_height,
                ):
                    raise EnhanceError(
                        "The saved image resolution does not "
                        "match the requested resolution."
                    )

                if (
                    JpegImagePlugin.get_sampling(image)
                    != 0
                ):
                    raise EnhanceError(
                        "The final JPEG does not use "
                        "4:4:4 chroma sampling."
                    )

                # Compare quantization tables against a Q97
                # reference generated by the same JPEG encoder.
                buffer = io.BytesIO()

                try:
                    with Image.new(
                        "RGB",
                        (16, 16),
                        (128, 128, 128),
                    ) as probe:
                        probe.save(
                            buffer,
                            format="JPEG",
                            quality=97,
                            subsampling=0,
                            optimize=False,
                            progressive=False,
                        )

                    buffer.seek(0)

                    with Image.open(buffer) as probe:
                        expected_tables = (
                            probe.quantization
                        )

                        actual_tables = (
                            image.quantization
                        )

                        if actual_tables != expected_tables:
                            raise EnhanceError(
                                "The final JPEG quantization "
                                "tables do not match quality 97."
                            )

                finally:
                    buffer.close()

                image.verify()

        except EnhanceError:
            raise

        except Exception as exc:
            raise EnhanceError(
                "The saved JPEG failed file validation."
            ) from exc

        decoded = cv2.imread(
            output_path,
            cv2.IMREAD_COLOR,
        )

        if decoded is None:
            raise EnhanceError(
                "The final JPEG could not be decoded."
            )

        try:
            if decoded.shape[:2] != (
                target_height,
                target_width,
            ):
                raise EnhanceError(
                    "The decoded JPEG has incorrect dimensions."
                )

            # ------------------------------------------------
            # Compare final JPEG against untouched Lanczos.
            # ------------------------------------------------

            raw_metrics = sr.quality_metrics(
                decoded,
                metadata["baseline_gray"],
            )

            sr.log_metrics(
                "final_jpeg_vs_raw_lanczos",
                raw_metrics,
            )

            # ------------------------------------------------
            # Compare against Lanczos encoded using the same
            # quality and chroma settings.
            # ------------------------------------------------

            jpeg_metrics = sr.quality_metrics(
                decoded,
                metadata["encoded_baseline_gray"],
            )

            sr.log_metrics(
                "final_jpeg_vs_q97_lanczos",
                jpeg_metrics,
            )

            # ------------------------------------------------
            # Verify colour stability.
            # ------------------------------------------------

            colour = sr.colour_metrics(
                decoded,
                metadata["colour_anchor"],
            )

            log.info(
                "SR_FINAL_COLOUR metrics=%s",
                colour,
            )

            clean_passed = sr.sharpness_ok(
                metadata["clean_metrics"]
            )

            raw_passed = sr.sharpness_ok(
                raw_metrics
            )

            jpeg_passed = sr.sharpness_ok(
                jpeg_metrics
            )

            colour_passed = sr.colour_ok(
                colour
            )

            log.info(
                "FINAL_JPEG_GATE "
                "clean=%s "
                "raw_lanczos=%s "
                "encoded_lanczos=%s "
                "colour=%s "
                "resolution=%dx%d "
                "quality=97 "
                "sampling=4:4:4",
                clean_passed,
                raw_passed,
                jpeg_passed,
                colour_passed,
                target_width,
                target_height,
            )

            if not clean_passed:
                raise EnhanceError(
                    "The clean reconstruction failed "
                    "sharpness verification."
                )

            if not raw_passed:
                raise EnhanceError(
                    "The final JPEG did not retain enough "
                    "structural sharpness improvement over "
                    "the original Lanczos upscale."
                )

            if not jpeg_passed:
                raise EnhanceError(
                    "The final JPEG did not outperform "
                    "the matching quality-97 Lanczos reference."
                )

            if not colour_passed:
                raise EnhanceError(
                    "The final image exceeded the permitted "
                    "colour or brightness difference."
                )

            return {
                "raw_lanczos": raw_metrics,
                "jpeg_lanczos": jpeg_metrics,
                "colour": colour,
                "quality_verified": True,
            }

        finally:
            del decoded

    # ========================================================
    # Complete high-resolution job
    # ========================================================

    def _run_super_resolution(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        started = time.perf_counter()

        original = None

        enhanced = None

        metadata = None

        temporary_output = (
            str(output_path) + ".verified.jpg"
        )

        completed = False

        try:
            if Path(output_path).suffix.lower() not in (
                ".jpg",
                ".jpeg",
            ):
                raise EnhanceError(
                    "High-resolution output requires "
                    "a JPEG filename."
                )

            if (
                Path(input_path).resolve()
                == Path(output_path).resolve()
            ):
                raise EnhanceError(
                    "Input and output files must be different."
                )

            info = self._preflight(
                input_path,
                mode,
            )

            original = self._read_original(
                input_path
            )

            if original.shape[:2] != (
                info["native_height"],
                info["native_width"],
            ):
                raise EnhanceError(
                    "The decoded source dimensions changed "
                    "unexpectedly."
                )

            width = info["width"]

            height = info["height"]

            target_width = info["target_width"]

            target_height = info["target_height"]

            log.info(
                "SR_JOB_STARTED "
                "mode=%s "
                "source=%dx%d "
                "target=%dx%d "
                "format=%s "
                "orientation=%d "
                "source_bytes=%d "
                "available_memory=%.1fMB",
                mode,
                width,
                height,
                target_width,
                target_height,
                info["format"],
                info["orientation"],
                os.path.getsize(input_path),
                sr.available_memory_mb(),
            )

            enhanced, metadata = (
                sr.enhance_super_resolution(
                    image=original,
                    target_width=target_width,
                    target_height=target_height,
                    is_jpeg=info["is_jpeg"],
                    orientation=info["orientation"],
                )
            )

            if not metadata.get("neural"):
                raise EnhanceError(
                    "Neural super-resolution was not performed."
                )

            if enhanced.shape[:2] != (
                target_height,
                target_width,
            ):
                raise EnhanceError(
                    "The enhanced image resolution is incorrect."
                )

            original = None

            gc.collect()

            # Never publish directly to the final filename
            # before completing verification.
            quality, size = sr.save_jpeg(
                enhanced,
                temporary_output,
            )

            enhanced = None

            gc.collect()

            verified = self._verify_encoded(
                temporary_output,
                target_width,
                target_height,
                metadata,
            )

            if quality != 97:
                raise EnhanceError(
                    "Unexpected JPEG quality."
                )

            if not verified["quality_verified"]:
                raise EnhanceError(
                    "The final image did not pass verification."
                )

            raw_metrics = verified[
                "raw_lanczos"
            ]

            jpeg_metrics = verified[
                "jpeg_lanczos"
            ]

            edge_gain = raw_metrics[
                "edge_gain_percent"
            ]

            acutance_gain = raw_metrics[
                "acutance_gain_percent"
            ]

            elapsed = (
                time.perf_counter() - started
            )

            image_type = (
                "portrait"
                if metadata["faces"] > 0
                else "landscape"
            )

            note = (
                f"Neural SR · JPEG Q97 · 4:4:4 · "
                f"Edge response +{edge_gain:.1f}% · "
                f"Acutance +{acutance_gain:.1f}% "
                "vs Lanczos"
            )

            if max(
                target_width / width,
                target_height / height,
            ) > 4.01:
                note += (
                    " · Final scale exceeds native 4×"
                )

            extras = {
                "original_width": width,
                "original_height": height,
                "target_width": target_width,
                "target_height": target_height,
                "output_bytes": size,
                "jpeg_quality": 97,
                "chroma": "4:4:4",
                "neural": True,
                "engine": "onnx",
                "model": sr.MODEL_PATH.name,
                "faces": metadata["faces"],
                "restored_faces": 0,
                "jpeg_deblocked": metadata[
                    "jpeg_deblocked"
                ],
                "grain": metadata["grain"],
                "detail_strength": metadata[
                    "strength"
                ],
                "quality_attempt": metadata[
                    "attempt"
                ],
                "quality_verified": True,
                "clean_metrics": metadata[
                    "clean_metrics"
                ],
                "reference_metrics": {
                    "edge": raw_metrics[
                        "baseline_edge"
                    ],
                    "acutance": raw_metrics[
                        "baseline_acutance"
                    ],
                },
                "final_metrics": raw_metrics,
                "matched_jpeg_metrics": jpeg_metrics,
                "colour_metrics": verified["colour"],
            }

            result = EnhanceResult(
                output_path=output_path,
                mode=mode,
                image_type=image_type,
                width=target_width,
                height=target_height,
                elapsed=elapsed,
                engine=(
                    "Real-ESRGAN x4v3 + "
                    "frequency-separated detail"
                ),
                note=note,
                extras=extras,
            )

            # Atomic publication after all checks pass.
            os.replace(
                temporary_output,
                output_path,
            )

            completed = True

            log.info(
                "SR_JOB_COMPLETED "
                "mode=%s "
                "resolution=%dx%d "
                "jpeg_quality=97 "
                "sampling=4:4:4 "
                "bytes=%d "
                "edge_gain=%.3f%% "
                "acutance_gain=%.3f%% "
                "elapsed=%.2fs "
                "available_memory=%.1fMB",
                mode,
                target_width,
                target_height,
                size,
                edge_gain,
                acutance_gain,
                elapsed,
                sr.available_memory_mb(),
            )

            return result

        except EnhanceError:
            raise

        except MemoryError as exc:
            log.exception(
                "SR_MEMORY_EXHAUSTED"
            )

            raise EnhanceError(
                "The server ran out of memory during neural "
                "enhancement. Increase the available memory "
                "or submit a smaller photograph."
            ) from exc

        except cv2.error as exc:
            log.exception(
                "SR_OPENCV_FAILURE"
            )

            raise EnhanceError(
                "The image reconstruction operation failed."
            ) from exc

        except Exception as exc:
            log.exception(
                "SR_UNEXPECTED_FAILURE"
            )

            raise EnhanceError(
                "High-resolution enhancement failed. "
                "No unverified output was delivered."
            ) from exc

        finally:
            original = None

            enhanced = None

            metadata = None

            for path in (
                temporary_output,
                temporary_output + ".part",
            ):
                try:
                    Path(path).unlink(
                        missing_ok=True
                    )

                except OSError:
                    log.warning(
                        "SR_TEMP_CLEANUP_FAILED path=%s",
                        path,
                    )

            if not completed:
                log.warning(
                    "SR_JOB_REJECTED mode=%s",
                    mode,
                )

            gc.collect()


def get_engine() -> DetailEngine:
    global _ENGINE

    if _ENGINE is None:
        _ENGINE = DetailEngine()

    return _ENGINE

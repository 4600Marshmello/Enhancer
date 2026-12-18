"""
Unified image-enhancement dispatcher.

Standard modes:
    Existing standard enhancement engine.

4K:
    Studio photographic enhancement.

8K:
    Existing legacy neural enhancement engine.

The legacy engine is loaded only when required.
"""

from __future__ import annotations

import asyncio
import logging
import threading

from typing import Optional

from core.base import (
    Engine,
    EnhanceError,
    EnhanceResult,
    MODES,
)

from core.enhancer import (
    get_engine as get_standard_engine,
)


log = logging.getLogger(__name__)


TARGETS = {
    "4k": 3840,
    "8k": 7680,
}


_ENGINE: Optional["DetailEngine"] = None

_ENGINE_LOCK = threading.Lock()


def output_suffix(mode: str) -> str:
    """
    High-resolution modes return JPEG.
    Standard modes retain PNG output.
    """

    if mode in TARGETS:
        return ".jpg"

    return ".png"


class DetailEngine(Engine):
    """
    Shared dispatcher for Telegram and web processing.
    """

    name = "studio-photographic-engine"

    def __init__(self) -> None:
        self.standard = get_standard_engine()

        self._legacy = None

        self._legacy_lock = threading.Lock()

        self.neural_lock = asyncio.Lock()

        self.processing_lock = threading.Lock()

        log.info(
            "DETAIL_ENGINE_READY "
            "standard=existing "
            "4k=studio "
            "8k=legacy-lazy"
        )

    @property
    def legacy(self):
        """
        Load the existing 8K implementation on demand.

        A missing legacy module must not prevent the
        standard modes or Studio 4K from importing.
        """

        if self._legacy is not None:
            return self._legacy

        with self._legacy_lock:
            if self._legacy is not None:
                return self._legacy

            try:
                from core.legacy_detail_engine import (
                    DetailEngine as LegacyDetailEngine,
                )

            except ModuleNotFoundError as exc:
                if exc.name == "core.legacy_detail_engine":
                    log.error(
                        "LEGACY_ENGINE_MISSING "
                        "file=core/legacy_detail_engine.py"
                    )

                    raise EnhanceError(
                        "The 8K enhancement engine is missing "
                        "from this deployment. Restore "
                        "core/legacy_detail_engine.py."
                    ) from exc

                log.exception(
                    "LEGACY_ENGINE_DEPENDENCY_MISSING"
                )

                raise EnhanceError(
                    "A required 8K enhancement dependency "
                    "is unavailable."
                ) from exc

            except ImportError as exc:
                log.exception(
                    "LEGACY_ENGINE_IMPORT_FAILED"
                )

                raise EnhanceError(
                    "The 8K enhancement engine could not "
                    "be initialized."
                ) from exc

            if LegacyDetailEngine is DetailEngine:
                raise EnhanceError(
                    "Invalid legacy enhancement configuration: "
                    "the legacy dispatcher references itself."
                )

            try:
                self._legacy = LegacyDetailEngine()

            except Exception as exc:
                log.exception(
                    "LEGACY_ENGINE_INITIALIZATION_FAILED"
                )

                raise EnhanceError(
                    "The 8K enhancement engine failed "
                    "to initialize."
                ) from exc

            log.info(
                "LEGACY_ENGINE_READY"
            )

            return self._legacy

    @staticmethod
    def _dimensions(
        width: int,
        height: int,
        mode: str,
    ) -> tuple[int, int]:
        """
        Calculate exact aspect-preserving dimensions.

        4K: 3840 pixels on the longest side.
        8K: 7680 pixels on the longest side.
        """

        if width < 1 or height < 1:
            raise EnhanceError(
                "Invalid original image dimensions."
            )

        if mode not in TARGETS:
            raise EnhanceError(
                f"Invalid high-resolution mode: {mode}"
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
                "Unable to calculate exact output dimensions."
            )

        return (
            target_width,
            target_height,
        )

    def _run_studio(
        self,
        input_path: str,
        output_path: str,
    ) -> EnhanceResult:
        """
        Execute Studio 4K in a background thread.
        """

        try:
            from core.studio4k import enhance_4k

        except ImportError as exc:
            log.exception(
                "STUDIO_ENGINE_IMPORT_FAILED"
            )

            raise EnhanceError(
                "The Studio 4K enhancement engine is "
                "not installed correctly."
            ) from exc

        with self.processing_lock:
            log.info(
                "STUDIO_DISPATCH_STARTED"
            )

            try:
                result = enhance_4k(
                    input_path,
                    output_path,
                )

            except EnhanceError:
                raise

            except MemoryError as exc:
                log.exception(
                    "STUDIO_MEMORY_EXHAUSTED"
                )

                raise EnhanceError(
                    "Insufficient memory for a verified "
                    "3840-pixel enhancement."
                ) from exc

            except Exception as exc:
                log.exception(
                    "STUDIO_DISPATCH_FAILED"
                )

                raise EnhanceError(
                    "The Studio 4K enhancement operation "
                    "could not be completed."
                ) from exc

            if result is None:
                raise EnhanceError(
                    "Studio 4K returned no enhancement result."
                )

            if max(
                result.width,
                result.height,
            ) != 3840:
                raise EnhanceError(
                    "Studio 4K returned incorrect dimensions."
                )

            extras = result.extras or {}

            if not extras.get(
                "quality_verified",
                False,
            ):
                raise EnhanceError(
                    "Studio 4K did not pass quality verification."
                )

            log.info(
                "STUDIO_DISPATCH_COMPLETED "
                "width=%d height=%d engine=%s "
                "verified=True",
                result.width,
                result.height,
                result.engine,
            )

            return result

    async def _enhance_studio(
        self,
        input_path: str,
        output_path: str,
    ) -> EnhanceResult:
        """
        Run 4K processing without blocking the event loop.
        """

        task = asyncio.create_task(
            asyncio.to_thread(
                self._run_studio,
                input_path,
                output_path,
            )
        )

        try:
            return await asyncio.shield(task)

        except asyncio.CancelledError:
            log.warning(
                "STUDIO_JOB_CANCEL_REQUESTED"
            )

            try:
                await task

            except Exception:
                log.exception(
                    "STUDIO_CANCELLED_JOB_TERMINATED"
                )

            raise

    async def enhance(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        """
        Main dispatcher shared by the existing workflows.
        """

        if mode not in MODES:
            raise EnhanceError(
                f"Unknown enhancement mode: {mode}"
            )

        if mode == "4k":
            async with self.neural_lock:
                return await self._enhance_studio(
                    input_path,
                    output_path,
                )

        if mode == "8k":
            async with self.neural_lock:
                return await self.legacy.enhance(
                    input_path,
                    output_path,
                    mode,
                )

        return await self.standard.enhance(
            input_path,
            output_path,
            mode,
        )


def get_engine() -> DetailEngine:
    """
    Return a shared dispatcher instance.
    """

    global _ENGINE

    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = DetailEngine()

    return _ENGINE

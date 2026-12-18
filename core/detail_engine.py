"""
Shared enhancement dispatcher.

4K:
    Studio photographic enhancement.

8K:
    Existing repository implementation.

Other modes:
    Existing repository implementation.
"""

from __future__ import annotations

import asyncio
import logging
import threading

from typing import Optional

from core.base import Engine, EnhanceError, EnhanceResult, MODES
from core.legacy_detail_engine import DetailEngine as LegacyDetailEngine


log = logging.getLogger(__name__)

_ENGINE: Optional["DetailEngine"] = None

TARGETS = {
    "4k": 3840,
    "8k": 7680,
}


def output_suffix(mode: str) -> str:
    return ".jpg" if mode in TARGETS else ".png"


class DetailEngine(Engine):
    name = "studio-photographic-engine"

    def __init__(self) -> None:
        self.legacy = LegacyDetailEngine()
        self.standard = self.legacy.standard

        self.neural_lock = asyncio.Lock()
        self.processing_lock = threading.Lock()

        log.info(
            "DETAIL_ENGINE_READY "
            "4k=studio-x4plus "
            "8k=legacy "
            "standard=legacy"
        )

    @staticmethod
    def _dimensions(
        width: int,
        height: int,
        mode: str,
    ) -> tuple[int, int]:
        if width < 1 or height < 1:
            raise EnhanceError(
                "Invalid image dimensions."
            )

        if mode == "4k":
            if width >= height:
                return (
                    3840,
                    max(1, round(height * 3840 / width)),
                )

            return (
                max(1, round(width * 3840 / height)),
                3840,
            )

        if mode == "8k":
            return LegacyDetailEngine._dimensions(
                width,
                height,
                mode,
            )

        raise EnhanceError(
            "Unknown high-resolution mode."
        )

    def _run_studio(
        self,
        input_path: str,
        output_path: str,
    ) -> EnhanceResult:
        from core.studio4k import enhance_4k

        with self.processing_lock:
            return enhance_4k(
                input_path,
                output_path,
            )

    async def enhance(
        self,
        input_path: str,
        output_path: str,
        mode: str,
    ) -> EnhanceResult:
        if mode not in MODES:
            raise EnhanceError(
                f"Unknown enhancement mode: {mode}"
            )

        if mode != "4k":
            return await self.legacy.enhance(
                input_path,
                output_path,
                mode,
            )

        async with self.neural_lock:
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
                try:
                    await task
                except Exception:
                    log.exception(
                        "Cancelled studio job terminated"
                    )

                raise


def get_engine() -> DetailEngine:
    global _ENGINE

    if _ENGINE is None:
        _ENGINE = DetailEngine()

    return _ENGINE

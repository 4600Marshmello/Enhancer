"""
Isolated Telegram image enhancement worker.

Executed with:

    python -m core.progress_worker INPUT OUTPUT MODE

JSON events are written to stdout.
Diagnostic logging is written to stderr.

The parent process owns:
- Telegram communication
- Database writes
- Deadlines
- Process termination
- Temporary-file cleanup
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import math
import sys
import time

from pathlib import Path


log = logging.getLogger("enhancement-worker")


def emit(event: str, **fields) -> None:
    payload = {
        "event": event,
        **fields,
    }

    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
        ),
        flush=True,
    )


class TileReporter:
    def __init__(self) -> None:
        self.completed = 0
        self.total = 0

        self.started = time.monotonic()

        self.last_report = 0.0

    def configure(
        self,
        width: int,
        height: int,
        tile_size: int,
    ) -> None:
        self.total = (
            math.ceil(width / tile_size)
            * math.ceil(height / tile_size)
        )

        self.completed = 0
        self.started = time.monotonic()

        emit(
            "tiles",
            completed=0,
            total=self.total,
            elapsed=0.0,
        )

    def increment(self) -> None:
        self.completed += 1

        now = time.monotonic()

        if (
            self.completed != self.total
            and self.completed != 1
            and now - self.last_report < 0.50
        ):
            return

        self.last_report = now

        emit(
            "tiles",
            completed=self.completed,
            total=self.total,
            elapsed=round(
                now - self.started,
                3,
            ),
        )


def install_natural_reporting(
    reporter: TileReporter,
) -> None:
    from core import natural

    original_enhance = natural.enhance
    original_tile = natural._process_tile

    @functools.wraps(original_enhance)
    def tracked_enhance(
        image,
        analysis,
        mode="auto",
    ):
        height, width = image.shape[:2]

        reporter.configure(
            width=width,
            height=height,
            tile_size=natural._tile_size(),
        )

        result = original_enhance(
            image,
            analysis,
            mode=mode,
        )

        emit(
            "stage",
            stage="Finalizing",
        )

        return result

    @functools.wraps(original_tile)
    def tracked_tile(*args, **kwargs):
        result = original_tile(
            *args,
            **kwargs,
        )

        reporter.increment()

        return result

    natural.enhance = tracked_enhance
    natural._process_tile = tracked_tile


def install_neural_reporting(
    reporter: TileReporter,
) -> None:
    from core import super_resolution as sr

    original_reconstruct = sr.reconstruct
    original_infer = sr._infer_tile
    original_fuse = sr.fuse_details

    @functools.wraps(original_reconstruct)
    def tracked_reconstruct(
        image,
        target_width,
        target_height,
        denoise_strength,
    ):
        height, width = image.shape[:2]

        reporter.configure(
            width=width,
            height=height,
            tile_size=sr.TILE_SIZE,
        )

        return original_reconstruct(
            image=image,
            target_width=target_width,
            target_height=target_height,
            denoise_strength=denoise_strength,
        )

    @functools.wraps(original_infer)
    def tracked_infer(*args, **kwargs):
        result = original_infer(
            *args,
            **kwargs,
        )

        reporter.increment()

        return result

    @functools.wraps(original_fuse)
    def tracked_fuse(*args, **kwargs):
        emit(
            "stage",
            stage="Finalizing",
        )

        return original_fuse(
            *args,
            **kwargs,
        )

    sr.reconstruct = tracked_reconstruct
    sr._infer_tile = tracked_infer
    sr.fuse_details = tracked_fuse


async def run(
    input_path: str,
    output_path: str,
    mode: str,
) -> int:
    from core import utils
    from core.base import MODES, EnhanceError
    from core.detail_engine import (
        get_engine,
        output_suffix,
    )
    from core.info import settings

    if mode not in MODES:
        raise EnhanceError(
            "Unknown enhancement mode."
        )

    expected_suffix = output_suffix(
        mode
    )

    if (
        Path(output_path).suffix.lower()
        != expected_suffix
    ):
        raise EnhanceError(
            "Invalid enhancement output format."
        )

    emit(
        "stage",
        stage="Validating",
    )

    try:
        width, height = utils.validate_image(
            input_path,
            settings.MAX_IMAGE_BYTES,
            settings.MAX_IMAGE_PIXELS,
        )

    except ValueError as exc:
        raise EnhanceError(
            str(exc)
        ) from exc

    emit(
        "source",
        width=width,
        height=height,
    )

    emit(
        "stage",
        stage="Analyzing",
    )

    reporter = TileReporter()

    if mode in ("4k", "8k"):
        install_neural_reporting(
            reporter
        )
    else:
        install_natural_reporting(
            reporter
        )

    result = await get_engine().enhance(
        input_path,
        output_path,
        mode,
    )

    path = Path(result.output_path)

    if (
        not path.is_file()
        or path.stat().st_size <= 0
    ):
        raise EnhanceError(
            "The enhancement produced an empty output file."
        )

    emit(
        "result",
        mode=result.mode,
        width=result.width,
        height=result.height,
        image_type=result.image_type,
        type_label=result.type_label,
        engine=result.engine,
        note=result.note,
        elapsed=round(
            result.elapsed,
            3,
        ),
        size=path.stat().st_size,
    )

    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        stream=sys.stderr,
        force=True,
    )

    if len(sys.argv) != 4:
        emit(
            "error",
            message="Invalid enhancement worker arguments.",
        )

        return 2

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    mode = sys.argv[3]

    try:
        return asyncio.run(
            run(
                input_path,
                output_path,
                mode,
            )
        )

    except MemoryError:
        log.exception(
            "Enhancement worker exhausted memory"
        )

        emit(
            "error",
            message=(
                "The server does not have enough memory "
                "to process this image."
            ),
        )

        return 3

    except Exception as exc:
        from core.base import EnhanceError

        log.exception(
            "Enhancement worker failed"
        )

        if isinstance(exc, EnhanceError):
            message = str(exc)
        else:
            message = (
                "The image processing engine failed. "
                "Please try another image or mode."
            )

        emit(
            "error",
            message=message[:500],
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )

"""
Verified Telegram delivery integration.

The original job supervision implementation lives in
handlers/job_control.py.

This module retains:
- Live progress
- Queue position
- /status
- Check Status button
- Per-job timeout
- Interrupted-job recovery
- Original permissions and quota handling

It replaces final image delivery and prevents compressed
4K and 8K preview messages.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os

from pathlib import Path

from PIL import Image, JpegImagePlugin

from pyrogram.enums import ParseMode

from core import utils
from core.base import EnhanceError

from handlers import job_control as control


log = logging.getLogger(__name__)


# Preserve the existing registered Telegram handlers.
callback_handler = control.callback_handler
status_command = control.status_command

# Preserve recovery integration with core.queue.
recover_interrupted_jobs = control.recover_interrupted_jobs


def _file_hash(path: str) -> str:
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _verify_result(
    path: str,
    mode: str,
) -> dict:
    if not os.path.isfile(path):
        raise EnhanceError(
            "The enhanced image file is missing."
        )

    size = os.path.getsize(path)

    if size <= 0:
        raise EnhanceError(
            "The enhanced image file is empty."
        )

    try:
        with Image.open(path) as image:
            width, height = image.size

            image_format = image.format

            if mode in ("4k", "8k"):
                expected = (
                    3840
                    if mode == "4k"
                    else 7680
                )

                if max(width, height) != expected:
                    raise EnhanceError(
                        f"Output verification failed: "
                        f"expected a {expected}px long side, "
                        f"received {width} × {height}. "
                        "The incorrectly sized file was not sent."
                    )

                if image_format != "JPEG":
                    raise EnhanceError(
                        "Expected a high-quality JPEG document."
                    )

                sampling = JpegImagePlugin.get_sampling(
                    image
                )

                if sampling != 0:
                    raise EnhanceError(
                        "The output JPEG failed the "
                        "4:4:4 chroma verification."
                    )

            image.verify()

    except EnhanceError:
        raise

    except Exception as exc:
        raise EnhanceError(
            "The enhanced file failed image verification."
        ) from exc

    checksum = _file_hash(path)

    metadata = {
        "width": width,
        "height": height,
        "size": size,
        "format": image_format,
        "sha256": checksum,
    }

    log.info(
        "OUTPUT_VERIFIED mode=%s dimensions=%dx%d "
        "format=%s bytes=%d sha256=%s",
        mode,
        width,
        height,
        image_format,
        size,
        checksum,
    )

    return metadata


async def verified_process_image(
    job,
    input_path: str,
    output_path: str,
) -> None:
    job.set_stage(
        "Downloading",
        1,
    )

    downloaded = await job.client.download_media(
        job.file_id,
        file_name=input_path,
        progress=job.download_progress,
    )

    if (
        not downloaded
        or not os.path.isfile(input_path)
        or os.path.getsize(input_path) <= 0
    ):
        raise EnhanceError(
            "Telegram could not download your original image. "
            "Please upload it again as a document."
        )

    input_size = os.path.getsize(
        input_path
    )

    input_hash = await asyncio.to_thread(
        _file_hash,
        input_path,
    )

    log.info(
        "DOWNLOAD_VERIFIED id=%s bytes=%d sha256=%s",
        job.job_id,
        input_size,
        input_hash,
    )

    job.percent = max(
        job.percent,
        12,
    )

    job.result = await control._run_enhancer(
        job,
        input_path,
        output_path,
    )

    job.set_stage(
        "Finalizing",
        89,
    )

    metadata = await asyncio.to_thread(
        _verify_result,
        output_path,
        job.mode,
    )

    width = metadata["width"]
    height = metadata["height"]
    size = metadata["size"]

    reported_width = int(
        job.result.get("width", 0)
    )

    reported_height = int(
        job.result.get("height", 0)
    )

    if (
        reported_width != width
        or reported_height != height
    ):
        raise EnhanceError(
            "The enhancement worker reported dimensions "
            "that do not match the saved image."
        )

    job.result.update(
        metadata
    )

    job.set_stage(
        "Uploading",
        90,
    )

    extension = Path(
        output_path
    ).suffix.lower()

    filename = (
        f"enhanced_{job.mode}_"
        f"{width}x{height}"
        f"{extension}"
    )

    caption = (
        f"✅ <b>{control.escape(job.label)}</b>\n\n"
        f"🖼 Resolution: <b>{width} × {height}</b>\n"
        f"📦 File size: {utils.format_bytes(size)}\n"
        f"⏱ Enhancement: "
        f"{control.duration(job.result.get('elapsed', 0))}"
    )

    if job.mode in ("4k", "8k"):
        caption += (
            "\n🎨 JPEG 4:4:4"
            "\n📄 Full-resolution document"
        )

    note = job.result.get(
        "note",
        "",
    )

    if note:
        caption += (
            "\n\n<i>"
            f"{control.escape(str(note)[:300])}"
            "</i>"
        )

    caption += (
        "\n\nDownload this document for the "
        "full-resolution image."
        "\n\n"
        f"🆔 <code>{control.escape(job.job_id)}</code>"
    )

    document = await job.client.send_document(
        chat_id=job.chat_id,
        document=output_path,
        file_name=filename,
        force_document=True,
        caption=caption,
        parse_mode=ParseMode.HTML,
        progress=job.upload_progress,
    )

    if document is None:
        raise EnhanceError(
            "Telegram did not confirm document delivery."
        )

    telegram_file = getattr(
        document,
        "document",
        None,
    )

    if telegram_file is None:
        raise EnhanceError(
            "Telegram did not return a document attachment. "
            "Full-resolution delivery could not be verified."
        )

    telegram_size = int(
        getattr(
            telegram_file,
            "file_size",
            0,
        )
        or 0
    )

    if telegram_size != size:
        log.error(
            "DOCUMENT_SIZE_MISMATCH id=%s "
            "local_bytes=%d telegram_bytes=%d",
            job.job_id,
            size,
            telegram_size,
        )

        raise EnhanceError(
            "Telegram reported a different file size. "
            "The delivered document could not be verified."
        )

    telegram_name = getattr(
        telegram_file,
        "file_name",
        None,
    )

    if (
        telegram_name
        and telegram_name != filename
    ):
        log.warning(
            "DOCUMENT_FILENAME_CHANGED id=%s "
            "expected=%s received=%s",
            job.job_id,
            filename,
            telegram_name,
        )

    job.delivered = True
    job.percent = 100

    job.result["document_message_id"] = (
        document.id
    )

    log.info(
        "DOCUMENT_DELIVERY_VERIFIED id=%s "
        "message_id=%s filename=%s "
        "dimensions=%dx%d local_bytes=%d "
        "telegram_bytes=%d sha256=%s",
        job.job_id,
        document.id,
        filename,
        width,
        height,
        size,
        telegram_size,
        metadata["sha256"],
    )


_original_preview = control._send_preview


async def selective_preview(
    job,
    output_path: str,
) -> None:
    if job.mode in ("4k", "8k"):
        log.info(
            "COMPRESSED_PREVIEW_DISABLED id=%s mode=%s",
            job.job_id,
            job.mode,
        )

        return

    await _original_preview(
        job,
        output_path,
    )


# Integrate with the existing queue, progress and timeout
# implementation without duplicating its supervision code.
control._process_image = verified_process_image
control._send_preview = selective_preview

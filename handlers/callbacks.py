"""
Telegram enhancement callbacks and result delivery.
"""

from __future__ import annotations

import functools
import html
import logging
import os

from pyrogram import Client
from pyrogram.enums import ParseMode
from pyrogram.types import CallbackQuery

from core import utils
from core.base import (
    MODE_LABELS,
    MODES,
    EnhanceError,
)
from core.database import db
from core.detail_engine import (
    get_engine,
    output_suffix,
)
from core.info import settings
from core.queue import job_queue

from plugins.commands import _help_text
from plugins.forcesub import (
    invite_link,
    is_subscribed,
)
from plugins.limits import user_key


log = logging.getLogger(__name__)


@Client.on_callback_query()
async def callback_handler(
    client: Client,
    query: CallbackQuery,
) -> None:
    data = query.data or ""

    if data == "help":
        await query.answer()

        try:
            await query.message.edit_text(
                _help_text(),
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )

        except Exception:
            log.debug(
                "Could not edit help message",
                exc_info=True,
            )

        return

    if data.startswith("job:"):
        await _handle_mode(
            client,
            query,
            data,
        )

        return

    await query.answer()


async def _handle_mode(
    client: Client,
    query: CallbackQuery,
    data: str,
) -> None:
    parts = data.split(":")

    if len(parts) != 3:
        await query.answer(
            "This button is no longer valid.",
            show_alert=True,
        )

        return

    _, job_id, mode = parts

    user = query.from_user

    if user is None:
        await query.answer(
            "Unable to identify the user.",
            show_alert=True,
        )

        return

    if mode not in MODES:
        await query.answer(
            "Unknown mode.",
            show_alert=True,
        )

        return

    job = await db.get_job(
        job_id
    )

    if job is None:
        await query.answer(
            "This job expired. Please send the photo again.",
            show_alert=True,
        )

        return

    if int(job.get("user_id", 0)) != user.id:
        await query.answer(
            "This is not your image.",
            show_alert=True,
        )

        return

    if job.get("status") != "pending":
        await query.answer(
            "This image is already being processed.",
            show_alert=True,
        )

        return

    if await db.is_banned(user.id):
        await query.answer(
            "You are not allowed to use this bot.",
            show_alert=True,
        )

        return

    if not await is_subscribed(
        client,
        user.id,
    ):
        link = await invite_link(
            client
        )

        if link:
            await query.answer(
                "Please join our channel first.",
                show_alert=True,
            )

            try:
                await query.message.edit_text(
                    "Please join our channel first "
                    f"to use the bot:\n{link}",
                    disable_web_page_preview=True,
                )

            except Exception:
                log.debug(
                    "Subscription message edit failed",
                    exc_info=True,
                )

        else:
            await query.answer(
                "Please join our channel first.",
                show_alert=True,
            )

        return

    allowed, used = await db.consume_quota(
        user_key(user.id),
        settings.DAILY_LIMIT,
    )

    if not allowed:
        await query.answer(
            (
                f"Daily limit reached "
                f"({settings.DAILY_LIMIT}). "
                "Come back tomorrow."
            ),
            show_alert=True,
        )

        return

    await query.answer(
        "Processing started"
    )

    progress_message = (
        "<b>Neural super-resolution</b>\n"
        "Reconstructing image details. Please wait..."
        if mode in ("4k", "8k")
        else (
            f"<b>{MODE_LABELS[mode]}</b>\n"
            "Processing, please wait..."
        )
    )

    try:
        await query.message.edit_text(
            progress_message,
            parse_mode=ParseMode.HTML,
        )

    except Exception:
        log.debug(
            "Progress message edit failed",
            exc_info=True,
        )

    update = {
        "mode": mode,
    }

    if query.message is not None:
        update["message_id"] = query.message.id

    await db.update_job(
        job_id,
        **update,
    )

    await job_queue.submit(
        job_id,
        functools.partial(
            _run_job,
            client,
            job_id,
            mode,
        ),
    )

    log.info(
        "Telegram job submitted: id=%s "
        "user=%s mode=%s used=%s",
        job_id,
        user.id,
        mode,
        used,
    )


async def _run_job(
    client: Client,
    job_id: str,
    mode: str,
) -> None:
    job = await db.get_job(
        job_id
    )

    if job is None:
        log.warning(
            "Telegram job disappeared: %s",
            job_id,
        )

        return

    chat_id = int(
        job["chat_id"]
    )

    message_id = int(
        job["message_id"]
    )

    in_path = utils.new_temp_path(
        ".jpg"
    )

    out_path = utils.new_temp_path(
        output_suffix(mode)
    )

    async def _edit(
        text: str,
    ) -> None:
        try:
            await client.edit_message_text(
                chat_id,
                message_id,
                text,
                parse_mode=ParseMode.HTML,
            )

        except Exception:
            log.debug(
                "Unable to update Telegram progress message",
                exc_info=True,
            )

    try:
        await db.update_job(
            job_id,
            status="processing",
        )

        downloaded = await client.download_media(
            job["file_id"],
            file_name=in_path,
        )

        if not downloaded:
            raise EnhanceError(
                "The original image could not be downloaded."
            )

        utils.validate_image(
            in_path,
            settings.MAX_IMAGE_BYTES,
            settings.MAX_IMAGE_PIXELS,
        )

        result = await get_engine().enhance(
            in_path,
            out_path,
            mode,
        )

        size = os.path.getsize(
            result.output_path
        )

        extension = os.path.splitext(
            result.output_path
        )[1].lower()

        caption = (
            f"<b>{MODE_LABELS.get(mode, mode)}</b>"
            f" · {html.escape(result.type_label)}\n"
            f"{result.width} × {result.height} px\n"
            f"{utils.format_bytes(size)}"
            f" · {result.elapsed:.1f}s"
        )

        if result.note:
            caption += (
                "\n\n<i>"
                f"{html.escape(result.note)}"
                "</i>"
            )

        if mode in ("4k", "8k"):
            caption += (
                "\n\nDownload this document to view "
                "the full-resolution result."
            )

        filename = (
            f"enhanced_{mode}_"
            f"{result.width}x{result.height}"
            f"{extension}"
        )

        await client.send_document(
            chat_id,
            result.output_path,
            caption=caption,
            file_name=filename,
            parse_mode=ParseMode.HTML,
        )

        await db.update_job(
            job_id,
            status="done",
            output_path=result.output_path,
            image_type=result.image_type,
            width=result.width,
            height=result.height,
            elapsed=round(result.elapsed, 2),
            engine=result.engine,
            note=result.note,
            output_bytes=size,
        )

        try:
            await client.send_photo(
                chat_id,
                result.output_path,
                caption=(
                    "Preview only. Download the document "
                    "above for full quality."
                ),
            )

        except Exception:
            log.warning(
                "Telegram preview failed: %s",
                job_id,
            )

        await _edit(
            f"<b>{MODE_LABELS.get(mode, mode)}</b>\n"
            f"{result.width} × {result.height} px\n"
            "Enhancement completed."
        )

        log.info(
            "Telegram job completed: id=%s "
            "engine=%s elapsed=%.2fs",
            job_id,
            result.engine,
            result.elapsed,
        )

    except (EnhanceError, ValueError) as exc:
        await db.update_job(
            job_id,
            status="failed",
            error=str(exc)[:500],
        )

        await _edit(
            "<b>Enhancement failed</b>\n"
            f"{html.escape(str(exc))}"
        )

        log.warning(
            "Telegram enhancement failed: id=%s error=%s",
            job_id,
            exc,
        )

    except Exception:
        await db.update_job(
            job_id,
            status="failed",
            error="Image enhancement failed.",
        )

        await _edit(
            "<b>Enhancement failed</b>\n"
            "Something went wrong. Please try again."
        )

        log.exception(
            "Telegram job crashed: %s",
            job_id,
        )

    finally:
        utils.remove(in_path)
        utils.remove(out_path)

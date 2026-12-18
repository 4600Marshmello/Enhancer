"""Inline button callbacks: run an enhancement job through the shared queue."""

from __future__ import annotations

import functools
import logging
import os

from pyrogram import Client
from pyrogram.enums import ParseMode
from pyrogram.types import CallbackQuery

from core import utils
from core.base import MODE_LABELS, MODES, EnhanceError
from core.database import db
from core.enhancer import get_engine
from core.info import settings
from core.queue import job_queue
from plugins.commands import _help_text
from plugins.forcesub import invite_link, is_subscribed
from plugins.limits import user_key

log = logging.getLogger(__name__)


@Client.on_callback_query()
async def callback_handler(client: Client, query: CallbackQuery) -> None:
    data = query.data or ""

    if data == "help":
        await query.answer()
        try:
            await query.message.edit_text(
                _help_text(), parse_mode=ParseMode.HTML, disable_web_page_preview=True
            )
        except Exception:  # noqa: BLE001
            pass
        return

    if data.startswith("job:"):
        await _handle_mode(client, query, data)
        return

    await query.answer()


async def _handle_mode(client: Client, query: CallbackQuery, data: str) -> None:
    parts = data.split(":")
    if len(parts) != 3:
        await query.answer("This button is no longer valid.", show_alert=True)
        return

    _, job_id, mode = parts
    user = query.from_user

    if mode not in MODES:
        await query.answer("Unknown mode.", show_alert=True)
        return

    job = await db.get_job(job_id)
    if job is None:
        await query.answer("This job expired. Please send the photo again.", show_alert=True)
        return
    if int(job.get("user_id", 0)) != user.id:
        await query.answer("This is not your image.", show_alert=True)
        return
    if job.get("status") != "pending":
        await query.answer("This image is already being processed.", show_alert=True)
        return
    if await db.is_banned(user.id):
        await query.answer("You are not allowed to use this bot.", show_alert=True)
        return

    if not await is_subscribed(client, user.id):
        link = await invite_link(client)
        if link:
            await query.answer("Please join our channel first.", show_alert=True)
            try:
                await query.message.edit_text(
                    f"Please join our channel to use the bot:\n{link}",
                    disable_web_page_preview=True,
                )
            except Exception:  # noqa: BLE001
                pass
        else:
            await query.answer("Please join our channel first.", show_alert=True)
        return

    allowed, used = await db.consume_quota(user_key(user.id), settings.DAILY_LIMIT)
    if not allowed:
        await query.answer(
            f"Daily limit reached ({settings.DAILY_LIMIT}). Come back tomorrow.",
            show_alert=True,
        )
        return

    await query.answer("Processing started")
    try:
        await query.message.edit_text(
            f"<b>{MODE_LABELS[mode]}</b>\nProcessing, please wait...",
            parse_mode=ParseMode.HTML,
        )
    except Exception:  # noqa: BLE001
        pass

    await db.update_job(job_id, mode=mode)
    await job_queue.submit(job_id, functools.partial(_run_job, client, job_id, mode))
    log.info("Job %s submitted (user=%s, mode=%s, used=%s)", job_id, user.id, mode, used)


async def _run_job(client: Client, job_id: str, mode: str) -> None:
    job = await db.get_job(job_id)
    if job is None:
        log.warning("Job %s disappeared before execution", job_id)
        return

    chat_id = int(job["chat_id"])
    message_id = int(job["message_id"])
    in_path = utils.new_temp_path(".jpg")
    out_path = utils.new_temp_path(".png")

    async def _edit(text: str) -> None:
        try:
            await client.edit_message_text(chat_id, message_id, text, parse_mode=ParseMode.HTML)
        except Exception:  # noqa: BLE001
            pass

    try:
        await db.update_job(job_id, status="processing")
        await client.download_media(job["file_id"], file_name=in_path)
        utils.validate_image(in_path, settings.MAX_IMAGE_BYTES, settings.MAX_IMAGE_PIXELS)

        result = await get_engine().enhance(in_path, out_path, mode)
        await db.update_job(job_id, status="done", output_path=out_path)

        size = os.path.getsize(out_path)
        caption = (
            f"<b>{MODE_LABELS.get(mode, mode)}</b> · {result.type_label}\n"
            f"{result.width} × {result.height} px · {utils.format_bytes(size)} · "
            f"{result.elapsed:.1f}s"
        )
        if result.note:
            caption += f"\n<i>{result.note}</i>"

        await client.send_document(
            chat_id,
            out_path,
            caption=caption,
            file_name=f"{mode}_{result.width}x{result.height}.png",
            parse_mode=ParseMode.HTML,
        )
        try:
            await client.send_photo(chat_id, out_path, caption="Preview")
        except Exception:  # noqa: BLE001
            log.warning("Photo preview failed for job %s", job_id)

        await _edit(f"<b>{MODE_LABELS.get(mode, mode)}</b> · {result.type_label}\nDone.")
        log.info("Job %s finished in %.1fs", job_id, result.elapsed)

    except (EnhanceError, ValueError) as exc:
        await db.update_job(job_id, status="failed", error=str(exc)[:500])
        await _edit(f"<b>Failed</b>\n{exc}")
        log.warning("Job %s failed: %s", job_id, exc)
    except Exception as exc:  # noqa: BLE001
        await db.update_job(job_id, status="failed", error=str(exc)[:500])
        await _edit("<b>Failed</b>\nSomething went wrong. Please try again.")
        log.exception("Job %s crashed", job_id)
    finally:
        utils.remove(in_path)
        utils.remove(out_path)

"""Admin commands: /stats, /broadcast, /ban, /unban."""

from __future__ import annotations

import asyncio
import logging

from pyrogram import Client, filters
from pyrogram.enums import ParseMode
from pyrogram.types import Message

from core.database import db
from core.info import settings
from core.queue import job_queue

log = logging.getLogger(__name__)


def _is_admin(user_id: int) -> bool:
    return user_id in settings.ADMINS


def _target_id(message: Message) -> int | None:
    if message.reply_to_message and message.reply_to_message.from_user:
        return message.reply_to_message.from_user.id
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) == 2:
        try:
            return int(parts[1].strip())
        except ValueError:
            return None
    return None


@Client.on_message(filters.command("stats") & filters.private)
async def stats_handler(client: Client, message: Message) -> None:
    if not _is_admin(message.from_user.id):
        return
    try:
        users = await db.count_users()
        total = await db.count_jobs()
        done = await db.count_jobs("done")
        failed = await db.count_jobs("failed")
        active = await db.count_jobs("processing") + await db.count_jobs("queued")
        today = await db.jobs_today()
        text = (
            "<b>Statistics</b>\n\n"
            f"Users: <b>{users}</b>\n"
            f"Jobs total: <b>{total}</b>\n"
            f"Jobs today: <b>{today}</b>\n"
            f"Done: <b>{done}</b> | Failed: <b>{failed}</b>\n"
            f"In queue: <b>{job_queue.pending}</b> | Active: <b>{active}</b>\n"
            f"Engine: <b>{settings.ENGINE}</b> | Workers: <b>{settings.WORKERS}</b>"
        )
        await message.reply_text(text, parse_mode=ParseMode.HTML)
    except Exception:  # noqa: BLE001
        log.exception("/stats failed")
        await message.reply_text("Could not read the statistics.")


@Client.on_message(filters.command("broadcast") & filters.private)
async def broadcast_handler(client: Client, message: Message) -> None:
    if not _is_admin(message.from_user.id):
        return

    reply = message.reply_to_message
    text = (message.text or "").split(maxsplit=1)
    plain = text[1].strip() if len(text) == 2 else ""

    if reply is None and not plain:
        await message.reply_text(
            "Usage: reply to a message with /broadcast, or send /broadcast your text."
        )
        return

    status = await message.reply_text("Broadcasting...")
    sent = failed = 0

    try:
        async for user_id in db.iter_user_ids():
            try:
                if reply is not None:
                    await client.copy_message(user_id, reply.chat.id, reply.id)
                else:
                    await client.send_message(user_id, plain)
                sent += 1
            except Exception:  # noqa: BLE001 - blocked / deleted accounts
                failed += 1
            await asyncio.sleep(0.05)
        await status.edit_text(
            f"Broadcast finished.\nSent: <b>{sent}</b>\nFailed: <b>{failed}</b>",
            parse_mode=ParseMode.HTML,
        )
    except Exception:  # noqa: BLE001
        log.exception("/broadcast failed")
        await status.edit_text("Broadcast aborted because of an internal error.")


@Client.on_message(filters.command("ban") & filters.private)
async def ban_handler(client: Client, message: Message) -> None:
    if not _is_admin(message.from_user.id):
        return
    target = _target_id(message)
    if target is None:
        await message.reply_text("Usage: /ban <user_id> or reply to a user message with /ban")
        return
    await db.set_ban(target, True)
    await message.reply_text(f"User {target} banned.")


@Client.on_message(filters.command("unban") & filters.private)
async def unban_handler(client: Client, message: Message) -> None:
    if not _is_admin(message.from_user.id):
        return
    target = _target_id(message)
    if target is None:
        await message.reply_text("Usage: /unban <user_id> or reply to a user message with /unban")
        return
    await db.set_ban(target, False)
    await message.reply_text(f"User {target} unbanned.")

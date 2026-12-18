"""Incoming photos / image documents -> mode keyboard (Auto preselected)."""

from __future__ import annotations

import logging
import secrets

from pyrogram import Client, filters
from pyrogram.enums import ParseMode
from pyrogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message

from core.base import MODE_LABELS, MODES
from core.database import db
from core.info import settings
from plugins.limits import remaining_quota, user_key

log = logging.getLogger(__name__)


def mode_keyboard(job_id: str) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for mode in MODES:
        row.append(
            InlineKeyboardButton(MODE_LABELS[mode], callback_data=f"job:{job_id}:{mode}")
        )
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return InlineKeyboardMarkup(rows)


@Client.on_message(filters.private & (filters.photo | filters.document))
async def photo_handler(client: Client, message: Message) -> None:
    user = message.from_user
    if user is None:
        return

    try:
        if await db.is_banned(user.id):
            await message.reply_text("You are not allowed to use this bot.")
            return

        await db.touch_user(user.id, user.first_name, user.username)

        payload = message.photo or message.document
        if payload is None:
            return

        if message.document is not None:
            mime = (message.document.mime_type or "").lower()
            if not mime.startswith("image/"):
                await message.reply_text("Please send an image file (JPEG, PNG, WebP...).")
                return

        file_size = getattr(payload, "file_size", 0) or 0
        if file_size > settings.MAX_IMAGE_BYTES:
            await message.reply_text(
                f"That file is too large. Maximum size is {settings.MAX_IMAGE_MB} MB."
            )
            return

        job_id = secrets.token_hex(8)
        await db.create_job(
            {
                "_id": job_id,
                "user_key": user_key(user.id),
                "user_id": user.id,
                "source": "bot",
                "status": "pending",
                "mode": None,
                "file_id": payload.file_id,
                "file_size": file_size,
                "chat_id": message.chat.id,
                "message_id": message.id,
            }
        )

        remaining = await remaining_quota(user_key(user.id))
        await message.reply_text(
            "<b>Choose a mode</b>\n\n"
            "<b>Auto</b> detects the image type and picks the best pipeline.\n\n"
            f"Remaining today: <b>{remaining}</b>",
            reply_markup=mode_keyboard(job_id),
            parse_mode=ParseMode.HTML,
            quote=True,
        )
        log.info("Job %s created for user %s (%s bytes)", job_id, user.id, file_size)

    except Exception:  # noqa: BLE001
        log.exception("photo_handler failed")
        try:
            await message.reply_text("Something went wrong. Please try again.")
        except Exception:  # noqa: BLE001
            pass

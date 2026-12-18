"""Public commands: /start and /help."""

from __future__ import annotations

import logging

from pyrogram import Client, filters
from pyrogram.enums import ParseMode
from pyrogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message

from core.base import MODE_HINTS, MODE_LABELS, MODES
from core.info import settings

log = logging.getLogger(__name__)


def _mode_lines() -> str:
    return "\n".join(
        f"• <b>{MODE_LABELS[mode]}</b> — {MODE_HINTS[mode]}" for mode in MODES
    )


def _start_text() -> str:
    return (
        "<b>Image Enhancer</b>\n\n"
        "Send a photo (or an image file) and I restore real detail: sharp eyes and "
        "lashes, visible pores, crisp jewellery and fabric, clean background blur.\n\n"
        "<b>Modes</b>\n"
        f"{_mode_lines()}\n\n"
        "<b>Auto</b> is the default: I detect the image type (portrait, jewellery, "
        "old photo, compressed JPEG, low light, landscape, text, anime) and run the "
        "matching pipeline.\n\n"
        f"Free limit: <b>{settings.DAILY_LIMIT}</b> images per day."
    )


def _help_text() -> str:
    return (
        "<b>How to use</b>\n\n"
        "1. Send a photo or an image document.\n"
        "2. Pick a mode (Auto is preselected).\n"
        "3. Wait — you get the full result as a file plus a preview, with the "
        "detected type, final resolution, file size and time.\n\n"
        "<b>Modes</b>\n"
        f"{_mode_lines()}\n\n"
        "<b>Tips</b>\n"
        "• For portraits use <b>Auto</b> or <b>Face</b> — skin texture is preserved, "
        "the face is not reshaped.\n"
        "• 8K needs a large server; smaller servers return 4K and say so.\n"
        "• Everything is processed on this server. Nothing is sent to a third-party API.\n\n"
        "<b>Limits</b>\n"
        f"• {settings.DAILY_LIMIT} images per day per user\n"
        f"• Max upload: {settings.MAX_IMAGE_MB} MB\n"
        "Results are not stored: files are deleted after sending."
    )


# Public constants kept for backwards compatibility with existing imports.
START_TEXT: str = _start_text()
HELP_TEXT: str = _help_text()


def _keyboard() -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton("How to use", callback_data="help")]]
    if settings.BASE_URL:
        rows.append([InlineKeyboardButton("Open the website", url=settings.BASE_URL)])
    if settings.FORCE_SUB_CHANNEL and settings.FORCE_SUB_CHANNEL.startswith("@"):
        rows.append(
            [
                InlineKeyboardButton(
                    "Our channel",
                    url=f"https://t.me/{settings.FORCE_SUB_CHANNEL.lstrip('@')}",
                )
            ]
        )
    return InlineKeyboardMarkup(rows)


@Client.on_message(filters.command("start") & filters.private)
async def start_handler(client: Client, message: Message) -> None:
    user = message.from_user
    log.info("/start from %s (%s)", user.id, user.first_name)
    await message.reply_text(
        START_TEXT,
        reply_markup=_keyboard(),
        parse_mode=ParseMode.HTML,
        disable_web_page_preview=True,
    )


@Client.on_message(filters.command("help") & filters.private)
async def help_handler(client: Client, message: Message) -> None:
    await message.reply_text(
        HELP_TEXT, reply_markup=_keyboard(), parse_mode=ParseMode.HTML
    )

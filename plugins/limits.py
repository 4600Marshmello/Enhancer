"""Daily free limit shared by the bot and the website."""

from __future__ import annotations

import logging

from core.database import db
from core.info import settings

log = logging.getLogger(__name__)


def user_key(user_id: int) -> str:
    return f"tg:{int(user_id)}"


def web_key(session_id: str) -> str:
    return f"web:{session_id}"


async def used_today(key: str) -> int:
    return await db.get_usage(key)


async def remaining_quota(key: str) -> int:
    used = await used_today(key)
    return max(0, settings.DAILY_LIMIT - used)


async def check_and_consume(key: str) -> tuple[bool, int]:
    """Try to consume one unit of the daily quota. Returns (allowed, used)."""
    return await db.consume_quota(key, settings.DAILY_LIMIT)

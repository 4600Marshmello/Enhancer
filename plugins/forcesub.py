"""Optional force-subscribe gate. Disabled when FORCE_SUB_CHANNEL is empty."""

from __future__ import annotations

import logging

from pyrogram import Client
from pyrogram.enums import ChatMemberStatus
from pyrogram.errors import RPCError

from core.info import settings

log = logging.getLogger(__name__)

_cached_link: str = ""

_JOINED = {
    ChatMemberStatus.MEMBER,
    ChatMemberStatus.ADMINISTRATOR,
    ChatMemberStatus.OWNER,
    ChatMemberStatus.RESTRICTED,
}


async def is_subscribed(client: Client, user_id: int) -> bool:
    channel = settings.FORCE_SUB_CHANNEL
    if not channel:
        return True
    try:
        member = await client.get_chat_member(channel, user_id)
        return member.status in _JOINED
    except RPCError as exc:
        log.warning("Force-sub check failed (%s); allowing user %s", exc, user_id)
        return True
    except Exception:  # noqa: BLE001
        log.exception("Force-sub check crashed; allowing user %s", user_id)
        return True


async def invite_link(client: Client) -> str:
    global _cached_link
    channel = settings.FORCE_SUB_CHANNEL
    if not channel:
        return ""
    if channel.startswith("@"):
        return f"https://t.me/{channel.lstrip('@')}"
    if channel.startswith("http://") or channel.startswith("https://"):
        return channel
    if _cached_link:
        return _cached_link
    try:
        _cached_link = await client.export_chat_invite_link(channel)
        return _cached_link
    except Exception:  # noqa: BLE001
        log.exception("Could not create an invite link for %s", channel)
        return ""

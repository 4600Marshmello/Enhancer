"""Pyrogram client construction + manual handler registration.

Pyrogram's built-in plugin loader only accepts a single string root, and its
naive ``getattr(obj, "handlers", ...)`` scan can pick up unrelated modules
such as ``logging.handlers``. We therefore import our handler modules
explicitly and only register **functions** that carry a real ``handlers`` list
produced by the ``@Client.on_*`` decorators.
"""

from __future__ import annotations

import importlib
import logging
from typing import Optional

from pyrogram import Client

from core.info import settings

log = logging.getLogger(__name__)

_bot: Optional[Client] = None
_me = None

# Modules that contain @Client.on_message / @Client.on_callback_query handlers.
_HANDLER_MODULES: tuple[str, ...] = (
    "handlers.photo",
    "handlers.callbacks",
    "plugins.commands",
    "plugins.admin",
)


def get_bot() -> Optional[Client]:
    """Return the singleton Pyrogram client (or None when not configured)."""
    global _bot
    if not settings.bot_enabled:
        log.warning("Telegram credentials missing - running in web-only mode")
        return None
    if _bot is None:
        _bot = Client(
            name="image-enhancer",
            api_id=settings.API_ID,
            api_hash=settings.API_HASH,
            bot_token=settings.BOT_TOKEN,
            workers=8,
            sleep_threshold=30,
            in_memory=True,
        )
        log.info("Pyrogram client created")
    return _bot


def load_handlers(client: Client) -> int:
    """Import every handler module and register the decorated functions.

    Returns the number of handlers registered.
    """
    registered = 0

    for module_name in _HANDLER_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001
            log.exception("Could not import handler module %s", module_name)
            continue

        for name, attr in vars(module).items():
            # Only real callables can carry @Client.on_* handler lists.
            # This filters out modules like ``logging`` (whose ``handlers``
            # attribute is the ``logging.handlers`` submodule, not a list).
            if not callable(attr):
                continue

            handlers = getattr(attr, "handlers", None)
            if not isinstance(handlers, list):
                continue

            for handler, group in handlers:
                try:
                    client.add_handler(handler, group)
                    registered += 1
                except Exception:  # noqa: BLE001
                    log.exception(
                        "Failed to register handler %s from %s",
                        name,
                        module_name,
                    )

    log.info("Registered %d Telegram handler(s)", registered)
    return registered


def set_me(me) -> None:
    global _me
    _me = me


def bot_username() -> str:
    return getattr(_me, "username", "") or ""


def bot_link() -> str:
    username = bot_username()
    return f"https://t.me/{username}" if username else ""

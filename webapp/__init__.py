"""Webapp package: template environment and shared request helpers."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from fastapi import Request
from jinja2 import ChoiceLoader, Environment, FileSystemLoader
from fastapi.templating import Jinja2Templates

from core.clients import bot_username
from core.info import settings

WEB_DIR = Path(__file__).resolve().parent

# Templates live in two places per the project layout: page templates in
# ``webapp/`` and the shared layout in ``webapp/templates/``. ChoiceLoader
# lets ``{% extends "base.html" %}`` resolve from both.
_env = Environment(
    loader=ChoiceLoader(
        [
            FileSystemLoader(str(WEB_DIR / "templates")),
            FileSystemLoader(str(WEB_DIR)),
        ]
    ),
    autoescape=True,
    trim_blocks=True,
    lstrip_blocks=True,
)

templates = Jinja2Templates(env=_env)


def client_key(request: Request) -> str:
    """Stable identity for quota + job ownership."""
    user_id = request.session.get("user_id")
    if user_id:
        return f"tg:{int(user_id)}"

    sid = request.session.get("sid")
    if not sid:
        sid = secrets.token_hex(8)
        request.session["sid"] = sid
    return f"web:{sid}"


def current_user(request: Request) -> dict[str, Any] | None:
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    return {
        "id": int(user_id),
        "first_name": request.session.get("first_name") or "User",
        "username": request.session.get("username") or "",
    }


def page_context(request: Request, **extra: Any) -> dict[str, Any]:
    context: dict[str, Any] = {
        "user": current_user(request),
        "bot_username": bot_username(),
        "base_url": settings.BASE_URL,
        "daily_limit": settings.DAILY_LIMIT,
        "max_image_mb": settings.MAX_IMAGE_MB,
    }
    context.update(extra)
    return context

"""Single entry point: starts FastAPI (uvicorn) and the Telegram bot together."""

from __future__ import annotations

import logging
import sys

from core.info import settings


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
        force=True,
    )
    logging.getLogger("pyrogram").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def main() -> None:
    configure_logging()
    log = logging.getLogger("main")
    log.info("Starting Image Enhancer on 0.0.0.0:%s", settings.PORT)
    log.info("Configuration: %s", settings.summary())

    import uvicorn

    from webapp.route import app  # imported late so logging is configured first

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=settings.PORT,
        log_level="info",
        access_log=False,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()

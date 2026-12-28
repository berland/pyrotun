import asyncio
import os
import traceback

import aiohttp

import pyrotun

logger = pyrotun.getLogger(__name__)


async def send_pushover(message: str, title: str = "Async App Error"):
    PUSHOVER_URL = "https://api.pushover.net/1/messages.json"
    payload = {
        "token": os.getenv("PUSHOVER_APIKEY"),
        "user": os.getenv("PUSHOVER_USER"),
        "title": title,
        "message": message,
        "priority": 1,
    }

    async with (
        aiohttp.ClientSession() as session,
        session.post(PUSHOVER_URL, data=payload) as resp,
    ):
        if resp.status != 200:
            err = await resp.text()
            logger.error(f"Failed to send pushover: {err}")


PUSHED_EXCEPTIONS = set()


def global_exception_handler(loop, context):
    exc = context.get("exception")

    logger.error(f"Caught exception and sending it to pushover {exc}", exc_info=exc)

    if exc:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        message = tb
    else:
        # No exception object, just a message
        message = context.get("message", "Unknown asyncio exception")

    # Pushover limit ~1024 chars
    message = message[-1000:]

    if "503 Service Temporarily Unavailable" in message:
        return

    if message not in PUSHED_EXCEPTIONS:
        asyncio.create_task(
            send_pushover(
                title="Unhandled asyncio exception",
                message=message,
            )
        )
        PUSHED_EXCEPTIONS.add(message)

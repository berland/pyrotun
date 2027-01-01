"""The openHAB Tibber binding sometimes loses its live websocket without
reporting an error, and never reconnects. The live items then expire to UNDEF
while the Tibber Pulse is still sending. Disabling and enabling the Thing
makes the binding reconnect."""

import asyncio
import socket
import time

import pyrotun
from pyrotun.errorhandling import send_pushover

logger = pyrotun.getLogger(__name__)

# LIVE_ITEM is linked to the live channel and expires after 30 s
match socket.gethostname():
    case "elvcat":
        LIVE_ITEM = "TibberAPILivePower"
        THING_UID = "tibber:tibberapi:elvatunet19"
    case _:
        LIVE_ITEM = "AMSpowerImport"
        THING_UID = "tibber:tibberapi:ratun40"
UNDEF_MINUTES_BEFORE_KICK = 3
DISABLED_SECONDS = 5
VERIFY_SECONDS = 120
VERIFY_INTERVAL_SECONDS = 5
# Do not keep restarting if the cause is outside openHAB. Failures back off longer.
SECONDS_BETWEEN_KICKS = 600
SECONDS_BETWEEN_KICKS_AFTER_FAILURE = 1800

_undef_checks = 0
_next_kick_allowed = float("-inf")
_busy = False


def _is_undef(state) -> bool:
    return str(state).upper() in ("UNDEF", "NULL")


async def _streaming_again(pers) -> bool:
    waited = 0
    while waited <= VERIFY_SECONDS:
        if not _is_undef(await pers.openhab.get_item(LIVE_ITEM)):
            return True
        await asyncio.sleep(VERIFY_INTERVAL_SECONDS)
        waited += VERIFY_INTERVAL_SECONDS
    return False


async def _restart_thing(pers) -> str:
    """Returns an empty string on success, otherwise what went wrong."""
    if not await pers.openhab.set_thing_enabled(THING_UID, False):
        return "Kunne ikke deaktivere Thing (sjekk OPENHAB_TOKEN/OPENHAB_USER)"
    await asyncio.sleep(DISABLED_SECONDS)
    if not await pers.openhab.set_thing_enabled(THING_UID, True):
        return "Kunne ikke aktivere Thing igjen, gjør det manuelt!"
    if not await _streaming_again(pers):
        return (
            f"Thing restartet, men {LIVE_ITEM} er fortsatt UNDEF etter "
            f"{VERIFY_SECONDS} s. Sjekk Tibber Pulse og nett."
        )
    return ""


async def kick_tibber_if_stale(pers) -> bool:
    """To be called once a minute. Returns True if the live feed was restored
    by restarting the Thing. Reports the outcome of any restart via Pushover."""
    global _undef_checks, _next_kick_allowed, _busy
    if _busy:
        return False
    if not _is_undef(await pers.openhab.get_item(LIVE_ITEM)):
        _undef_checks = 0
        return False
    _undef_checks += 1
    if _undef_checks < UNDEF_MINUTES_BEFORE_KICK:
        return False
    if time.monotonic() < _next_kick_allowed:
        return False

    _busy = True
    try:
        logger.error(" ** %s has been UNDEF, restarting %s", LIVE_ITEM, THING_UID)
        problem = await _restart_thing(pers)
    finally:
        _busy = False

    _undef_checks = 0
    if problem:
        _next_kick_allowed = time.monotonic() + SECONDS_BETWEEN_KICKS_AFTER_FAILURE
        logger.error(" ** Tibber watchdog: %s", problem)
        await send_pushover(problem, title="Tibber-watchdog feilet")
        return False
    _next_kick_allowed = time.monotonic() + SECONDS_BETWEEN_KICKS
    logger.warning(" ** Tibber live feed restored after restarting %s", THING_UID)
    await send_pushover(
        "Tibber-bindingen mistet live-strømmen. Thing restartet, og målingene "
        "kommer nå igjen.",
        title="Tibber-watchdog fikset det",
    )
    return True

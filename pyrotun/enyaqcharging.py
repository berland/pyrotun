"""Stops and resumes charging of the Enyaq through the Skoda API, on request
from the power control in openhab-elv (effekt.py).

Cutting power to the car charger (Ogemray) is a blunt way to stop charging, and
the car does not always resume when power returns. effekt.py therefore asks the
car to stop first and only cuts power if the car keeps drawing power. It writes
STOP or START to COMMAND_ITEM, which is consumed here."""

import asyncio
import os
import time

from aiohttp import ClientSession
from myskoda import MySkoda
from myskoda.models.charging import ChargingState

import pyrotun
from pyrotun.errorhandling import send_pushover

logger = pyrotun.getLogger(__name__)

COMMAND_ITEM = "OgemrayBillader_bilkommando"
POWER_ITEM = "OgemrayBillader_effekt"
IDLE = "IDLE"
CHARGING_WATT = 100  # the same limit effekt.py uses for "is charging"
START_INTERVAL_SECONDS = 45
# The car needs some time to notice that power has returned
START_GIVE_UP_SECONDS = 600

_busy = False


async def _with_skoda(action):
    async with ClientSession() as session:
        myskoda = MySkoda(session, mqtt_enabled=False)
        await myskoda.connect(
            os.environ["SKODA_USERNAME"], os.environ["SKODA_PASSWORD"]
        )
        return await action(myskoda, os.environ["SKODA_VIN"])


async def _stop_charging(myskoda, vin) -> None:
    await myskoda.rest_api.stop_charging(vin)


async def _start_unless_done(myskoda, vin) -> bool:
    """Returns True when there is nothing more to start."""
    charge = await myskoda.get_charging(vin)
    status = charge.status
    if status is not None:
        if status.state in (ChargingState.CHARGING, ChargingState.CONNECT_CABLE):
            return True
        soc = status.battery.state_of_charge_in_percent
        target = charge.settings.target_state_of_charge_in_percent
        if soc is not None and target is not None and soc >= target:
            return True
    await myskoda.rest_api.start_charging(vin)
    return False


async def stop(pers) -> None:
    try:
        await _with_skoda(_stop_charging)
        logger.info("Asked the Enyaq to stop charging")
    except Exception as err:  # noqa: BLE001
        # No need to escalate: effekt.py cuts the power if the car keeps charging
        logger.warning(f"Could not ask the Enyaq to stop charging: {err!r}")


async def start(pers) -> None:
    give_up_at = time.monotonic() + START_GIVE_UP_SECONDS
    while time.monotonic() < give_up_at:
        if await pers.openhab.get_item(COMMAND_ITEM) != IDLE:
            return  # a newer command takes over
        power = await pers.openhab.get_item(POWER_ITEM, datatype=float, backupvalue=0)
        if power > CHARGING_WATT:
            logger.info("The Enyaq is charging again")
            return
        try:
            if await _with_skoda(_start_unless_done):
                logger.info("The Enyaq needs no charging start")
                return
            logger.info("Asked the Enyaq to start charging")
        except Exception as err:  # noqa: BLE001
            logger.warning(f"Could not ask the Enyaq to start charging: {err!r}")
        await asyncio.sleep(START_INTERVAL_SECONDS)
    await send_pushover(
        "Bilen startet ikke lading igjen etter at strømmen kom tilbake",
        title="Elvatunet lader",
    )


async def handle_command(pers) -> None:
    global _busy
    if _busy:
        return
    _busy = True
    try:
        command = await pers.openhab.get_item(COMMAND_ITEM)
        if command not in ("STOP", "START"):
            return
        await pers.openhab.set_item(COMMAND_ITEM, IDLE)
        if command == "STOP":
            await stop(pers)
        else:
            await start(pers)
    finally:
        _busy = False

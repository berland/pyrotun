import argparse
import asyncio
import json
import time
from contextlib import suppress

import dotenv

import pyrotun
import pyrotun.persist

logger = pyrotun.getLogger(__name__)

PERS = None

# Both the command and the display item for the water target
WATER_TARGET_ITEM = "Varmtvannsbereder_temperaturtarget"
RETRY_AFTER_FAILURE_SECONDS = 900
_NEXT_WRITE_ATTEMPT = 0.0


async def amain(pers=None, dryrun=False, debug=False, set_target=None):
    close_pers = False
    if pers is None:
        PERS = pyrotun.persist.PyrotunPersistence()
        dotenv.load_dotenv()
        close_pers = True
    else:
        PERS = pers

    if PERS.myuplink is None:
        await PERS.ainit(["myuplink", "openhab"])
    assert PERS is not None
    assert PERS.myuplink is not None

    while PERS.myuplink.access_token is None:
        await asyncio.sleep(0.01)
    while PERS.myuplink.vvb_device_id is None:
        await asyncio.sleep(0.01)

    if debug:
        res = await PERS.myuplink.get(
            f"v2/devices/{PERS.myuplink.vvb_device_id}/points"
        )
        assert res is not None
        points = json.loads(res)
        for point in points:
            writable = " WRITABLE" if point.get("writable") else ""
            limits = ""
            if point.get("writable"):
                limits = (
                    f" [min={point.get('minValue')} max={point.get('maxValue')}"
                    f" step={point.get('stepValue')}]"
                )
            print(
                f"{point['parameterName']} = {point['value']}"
                f" (id={point['parameterId']}, unit={point.get('parameterUnit')})"
                f"{writable}{limits}"
            )

    if set_target is not None:
        if not await PERS.myuplink.set_water_target(set_target, dryrun=dryrun):
            logger.error("Failed to set water target")
    elif not dryrun:
        await update_openhab(PERS)

    if close_pers:
        await PERS.aclose()


async def update_openhab(pers):
    logger.info("Pulling data from myuplink to OpenHAB")
    assert pers.myuplink is not None
    result = None
    attempt = 0
    while result is None and attempt < 5:
        attempt += 1
        with suppress(asyncio.TimeoutError):
            result = await pers.myuplink.get(
                f"v2/devices/{pers.myuplink.vvb_device_id}/points"
            )
        if result is not None:
            datapoints = {
                point["parameterName"]: point["value"] for point in json.loads(result)
            }
            pending = await apply_water_target(pers, datapoints.get("Setpoint"))
            for p_name, value in datapoints.items():
                if p_name == "Setpoint" and pending:
                    continue  # Do not overwrite a command not yet applied
                if p_name in pers.myuplink.config:
                    await pers.openhab.set_item(
                        pers.myuplink.config[p_name], value, log=True
                    )
        if result is None:
            await asyncio.sleep(5)


async def apply_water_target(pers, actual_target) -> bool:
    """Make the heater follow the OpenHAB item, if they differ.

    Must run before the item is overwritten with the heater value. Returns True
    if the item differs from the heater, so it must not be overwritten now."""
    global _NEXT_WRITE_ATTEMPT  # noqa: PLW0603
    if actual_target is None:
        return False
    try:
        wanted = float(await pers.openhab.get_item(WATER_TARGET_ITEM))
    except (KeyError, ValueError):
        return False  # Item missing, NULL or UNDEF
    if abs(wanted - float(actual_target)) < 0.05:
        return False
    if time.monotonic() < _NEXT_WRITE_ATTEMPT:
        return True
    success = await pers.myuplink.set_water_target(wanted, dryrun=pers.openhab.readonly)
    if not success:
        _NEXT_WRITE_ATTEMPT = time.monotonic() + RETRY_AFTER_FAILURE_SECONDS
    # Even on success the heater value reported now is stale, keep the item
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--debug", "-d", action="store_true", help="Debug mode, pretty print json data"
    )
    parser.add_argument(
        "--dryrun",
        "--dry",
        action="store_true",
        help="Dry run, do not submit to OpenHAB",
    )
    parser.add_argument(
        "--set-target",
        type=float,
        help="Set water heater target temperature (degrees Celsius)",
    )
    args = parser.parse_args()
    asyncio.run(
        amain(
            pers=None,
            dryrun=args.dryrun,
            debug=args.debug,
            set_target=args.set_target,
        )
    )

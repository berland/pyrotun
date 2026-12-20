"""Control of the Zaptec charger from pyrotun.

Currently contains a failsafe: stop charging if the projected usage of the
whole house for the current hour exceeds a limit, and resume charging later
when it is safe.

Tibber also controls the charger, this is only a backstop for when it fails to
limit the hourly power peak. To be run every minute, by calling
check(pers, house_limit_wh). The limit is a parameter to every call since it
changes during the month, as the tariff steps are passed.
"""

import argparse
import asyncio
import datetime
import math
from dataclasses import dataclass
from typing import List, Optional

import dotenv

import pyrotun
from pyrotun import persist, powercontroller

logger = pyrotun.getLogger(__name__)

CONSECUTIVE_MINUTES = 2
RESUME_AFTER = datetime.timedelta(minutes=15)

MODE_DISCONNECTED = 1
MODE_CHARGING = 3


@dataclass
class FailsafeState:
    over_count: int = 0
    stopped_at: Optional[datetime.datetime] = None
    charge_power_when_stopped_w: float = 0.0


# Lost on restart, which at worst delays a stop by a minute or two, or means
# that charging is not resumed by us after a restart.
STATE = FailsafeState()


def decide(
    state: FailsafeState,
    now: datetime.datetime,
    house_est_wh: float,
    house_limit_wh: float,
    mode: int,
    charge_power_w: float,
) -> str:
    """Return "stop", "resume" or "nothing".

    Updates state.over_count (and clears stopped_at if charging was resumed
    elsewhere). The caller must set stopped_at/charge_power_when_stopped_w
    after a successful stop.

    house_est_wh is the projected usage of the whole house in Wh for the
    current hour, house_limit_wh the limit for it, mode is the Zaptec
    ChargerOperationMode (StateId 710), and charge_power_w the current charge
    power (StateId 513)."""
    if math.isnan(house_est_wh):
        state.over_count = 0
        return "nothing"

    if state.stopped_at is not None:
        if mode in (MODE_CHARGING, MODE_DISCONNECTED):
            # Someone else resumed charging, or the car was unplugged
            state.stopped_at = None
            return "nothing"
        if now - state.stopped_at < RESUME_AFTER:
            return "nothing"
        # Resume only if the rest of the hour at the previous charge power fits
        remaining_hour = 1 - (now.minute * 60 + now.second) / 3600
        projected = house_est_wh + state.charge_power_when_stopped_w * remaining_hour
        return "resume" if projected < house_limit_wh else "nothing"

    if mode != MODE_CHARGING:
        state.over_count = 0
        return "nothing"
    state.over_count = state.over_count + 1 if house_est_wh > house_limit_wh else 0
    return "stop" if state.over_count >= CONSECUTIVE_MINUTES else "nothing"


async def check(pers, house_limit_wh: float, dryrun: bool = False) -> None:
    zaptec_state = await pers.zaptec.get_state()
    if not zaptec_state:
        logger.warning("Zaptec failsafe: no state from Zaptec, doing nothing")
        return
    house_est_wh = await powercontroller.estimate_currenthourusage(pers)
    mode = int(float(zaptec_state.get(710) or 0))
    charge_power_w = float(zaptec_state.get(513) or 0)
    now = datetime.datetime.now()

    action = decide(STATE, now, house_est_wh, house_limit_wh, mode, charge_power_w)
    if action == "nothing":
        return
    if dryrun or pers.readonly:
        logger.info(
            "Zaptec failsafe: would have done %s (house estimate %s Wh, limit %s Wh)",
            action,
            house_est_wh,
            house_limit_wh,
        )
        return
    if action == "stop":
        logger.warning(
            "Zaptec failsafe: projected house usage %s Wh this hour exceeds "
            "%s Wh, stopping charging",
            house_est_wh,
            house_limit_wh,
        )
        if await pers.zaptec.stop_charging():
            STATE.stopped_at = now
            STATE.charge_power_when_stopped_w = charge_power_w
            STATE.over_count = 0
    elif action == "resume":
        logger.info("Zaptec failsafe: projection is safe, resuming charging")
        if await pers.zaptec.start_charging():
            STATE.stopped_at = None


async def amain(
    pers=None, house_limit_wh: Optional[float] = None, dryrun: bool = False
) -> None:
    """Standalone run. Without an explicit limit, use the one powercontroller
    derives from this month's highest hours."""
    close_pers = False
    if pers is None:
        pers = persist.PyrotunPersistence()
        dotenv.load_dotenv()
        await pers.ainit(["zaptec", "influxdb", "openhab"])
        close_pers = True
    if house_limit_wh is None:
        hourmaxes: List[float] = list(
            (await powercontroller.monthly_hourmaxes(pers)).values
        )
        house_limit_wh = powercontroller.currentlimit_from_hourmaxes(hourmaxes)
    await check(pers, house_limit_wh, dryrun=dryrun)
    if close_pers:
        await pers.aclose()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("--limit", type=float, default=None, help="House limit in Wh")
    args = parser.parse_args()
    asyncio.run(amain(pers=None, house_limit_wh=args.limit, dryrun=args.dryrun))


if __name__ == "__main__":
    main()

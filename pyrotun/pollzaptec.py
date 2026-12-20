import asyncio
import json
from pathlib import Path

import dotenv
import yaml

import pyrotun
import pyrotun.persist

logger = pyrotun.getLogger(__name__)

CONFIG_FILE = "zaptecopenhab.yml"

OPERATION_MODES = {
    0: "Unknown",
    1: "Disconnected",
    2: "Connected - Waiting",
    3: "Charging",
    5: "Finished",
}


def parse_meter_value(value) -> float:
    """StateId 554 is either a plain number or an OCMF string with readings (RD)
    whose last entry holds the cumulative kWh in "RV"."""
    text = str(value)
    if text.startswith("OCMF|"):
        payload = json.loads(text.split("|")[1])
        return float(payload["RD"][-1]["RV"])
    return float(text)


async def amain(pers=None, debug=False):
    close_pers = False
    if pers is None:
        pers = pyrotun.persist.PyrotunPersistence()
        dotenv.load_dotenv()
        close_pers = True
    if pers.zaptec is None or pers.openhab is None:
        await pers.ainit(["zaptec", "openhab"])

    await post_zaptecdata_to_openhab(pers)

    if close_pers:
        await pers.aclose()


async def post_zaptecdata_to_openhab(pers) -> None:
    config = yaml.safe_load(
        (Path(__file__).parent / CONFIG_FILE).read_text(encoding="utf-8")
    )
    state = await pers.zaptec.get_state()
    if not state:
        logger.warning("No state data from Zaptec")
        return
    for conf_item in config:
        value = state.get(conf_item["stateid"])
        if value is None:
            continue
        try:
            if conf_item["type"] == "mode":
                value = OPERATION_MODES.get(int(float(value)), f"Mode {value}")
            elif conf_item["type"] == "meter":
                value = parse_meter_value(value)
            else:
                value = float(value)
        except (ValueError, KeyError, IndexError, TypeError):
            logger.warning("Bad Zaptec value %s for %s", value, conf_item["name"])
            continue
        await pers.openhab.set_item(conf_item["openhab_item"], str(value), log=True)


if __name__ == "__main__":
    asyncio.run(amain(pers=None))

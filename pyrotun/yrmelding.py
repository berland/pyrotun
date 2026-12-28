import asyncio
import datetime
import os
from pathlib import Path

import astral
import dotenv
from astral.sun import sun  # noqa

import pyrotun
import pyrotun.connections.openhab
import pyrotun.connections.yr
from pyrotun import persist

logger = pyrotun.getLogger()


dotenv.load_dotenv()
LONGITUDE = os.getenv("LOCAL_LONGITUDE")
LATITUDE = os.getenv("LOCAL_LATITUDE")
MET_CLIENT_ID = os.getenv("FROST_CLIENT_ID")
MET_LOCATION_ID = "1-92917"  # Used to fetch meteogram svg
# METEOGRAM_SVG_FILENAME = Path("/etc/openhab/html/meteogram.svg")
METEOGRAM_SVG_FILENAME = Path("/var/www/html/webcam/meteogram.svg")


async def main(pers=None):
    close_pers_here = False
    if pers is None:
        pers = persist.PyrotunPersistence()
        close_pers_here = True
        await pers.ainit(requested=["openhab", "yr", "powermodels", "influxdb"])

    # print(pers.yr.symbolcodedict)
    forecast_df = await pers.yr.forecast()
    if forecast_df.empty:
        logger.warning("Got empty dataframe from yr forecast.")
        return

    svg = await pers.yr.get_svg_meteogram(MET_LOCATION_ID)
    svg = pyrotun.connections.yr.crop_svg_meteogram(svg)
    filename = METEOGRAM_SVG_FILENAME
    if not filename.parent.exists():
        filename = filename.name
    Path(filename).write_text(svg)
    logger.info("Wrote cropped meteogram to %s", filename)

    # Predict sunheight:
    city = astral.LocationInfo(
        "HOME", os.getenv("LOCAL_CITY"), os.getenv("TIMEZOME"), LATITUDE, LONGITUDE
    )
    forecast_df["sunheight"] = [
        astral.sun.elevation(city.observer, timepoint + datetime.timedelta(minutes=30))
        for timepoint in forecast_df.index
    ]

    irradiation_product = (
        forecast_df["sunheight"].clip(0, 90)
        * (1 - forecast_df["cloud_area_fraction"] / 100)
    ) / 100
    await pers.openhab.set_item(
        "Yr_irradiation_now", irradiation_product.iloc[0], log=True
    )
    await pers.openhab.set_item(
        "Yr_irradiation_next12", irradiation_product.iloc[0:12].sum(), log=True
    )
    await pers.openhab.set_item(
        "Yr_irradiation_next24", irradiation_product.iloc[0:24].sum(), log=True
    )
    # Calculate how much the sun will increase the house temperature:
    if pers.powermodels is not None and pers.powermodels.sunheatingmodel is not None:
        soloppvarming = pers.powermodels.sunheatingmodel.predict(
            [[irradiation_product[0:12].sum()]]
        ) - pers.powermodels.sunheatingmodel.predict([[0]])
        await pers.openhab.set_item(
            "Estimert_soloppvarming",
            round(min(max(float(soloppvarming), 0), 5), 1),
            log=True,
        )

    # Each column in the forecast dataframe has its own item in OpenHAB:
    for yr_item in forecast_df.columns:
        if "percentile" in yr_item:
            continue
        try:
            await pers.openhab.set_item(
                "Yr_" + yr_item, forecast_df.iloc[0][yr_item], log=True
            )
        except Exception:
            # A column from met.no without a matching item must not stop the rest
            logger.exception("Could not set Yr_%s", yr_item)

    # YrMaksTempNeste6timer
    await pers.openhab.set_item(
        "YrMaksTempNeste6timer", forecast_df.head(6)["air_temperature"].max()
    )

    if close_pers_here:
        await pers.aclose()


if __name__ == "__main__":
    asyncio.run(main())

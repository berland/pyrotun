import argparse
import asyncio
import datetime
import io
import sqlite3
from pathlib import Path

import activereader
import dotenv
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import watchfiles
from geopy import distance

import pyrotun
import pyrotun.persist
from pyrotun import exercise_archive

dotenv.load_dotenv()

TUESDAY = 1
THURSDAY = 3
SATURDAY = 5

EXERCISE_DIR = Path.home() / "polar_dump"

logger = pyrotun.getLogger(__name__)

# midpoints = pd.read_csv("intervaller.csv").groupby("category")
#                          .agg("mean")[["lon", "lat"]]
# midpoints.to_dict(orient="index")
LAP_CENTROIDS = {
    "torsdag40s": {"lon": 5.282329871212935, "lat": 60.29923441179828},
    "torsdag3000": {"lon": 5.2924457330164, "lat": 60.29050007675862},
    "siljulang": {"lon": 5.304600518840247, "lat": 60.29737223157386},
    "silju200": {"lon": 5.317422952368899, "lat": 60.291241335829895},
    "siljubakkedrag": {"lon": 5.310992, "lat": 60.292640},
    "silju400": {"lon": 5.317486788439951, "lat": 60.29053396667061},
    "torsdag200": {"lon": 5.318714879288788, "lat": 60.29041950444813},
    "tirsdag200": {"lon": 5.319548818252679, "lat": 60.29029686700665},
    "tirsdag500": {"lon": 5.341696926437765, "lat": 60.27289127429241},
    "tirsdag1000": {"lon": 5.3658868288692, "lat": 60.27033820109348},
    "work": {"lon": 5.288397, "lat": 60.298407},
    "home": {"lon": 5.323187, "lat": 60.290948},
}


def speed_to_pace(speed_mps: float) -> str:
    """convert meters pr seconds (as a float) to a runner readable pace string"""
    if speed_mps <= 0:
        return float("inf")  # Avoid division by zero or negative speeds
    pace_min_per_km = (1000 / speed_mps) / 60
    minutes = int(pace_min_per_km)
    seconds = int((pace_min_per_km - minutes) * 60)
    return f"{minutes}:{seconds:02d}"


def seconds_pr_km_to_pace(seconds: int) -> str:
    """convert seconds pr kilometer to runner readable pace string"""
    minutes = int(seconds / 60)
    seconds = int(seconds - minutes * 60)
    return f"{minutes}:{seconds:02d}"


def lap_to_dict(
    lap: activereader.tcx.Lap,
    explicit_distance=None,
    suspicious_hr: bool = False,  # Set to true if optical HR has been used
    recovery_lap: activereader.tcx.Lap
    | None = None,  # Recovery lap is the preceding lap
) -> dict:
    lats = [p.lat for p in lap.trackpoints if p.lat is not None]
    lons = [p.lon for p in lap.trackpoints if p.lon is not None]
    if explicit_distance is not None:
        # Meters per second
        pace = explicit_distance / lap.total_time_s
    else:
        # Meters per second
        pace = lap.avg_speed_ms
    expected_hr_avg = None
    if not suspicious_hr and pace is not None and pace > 3.0:
        # This model is deprecated..
        expected_hr_avg = 130 + (pace - 3.854) * (170 - 130) / (5.04 - 3.854)
    if recovery_lap is not None and not suspicious_hr:
        try:
            hr_drop = recovery_lap.trackpoints[0].hr - recovery_lap.trackpoints[-1].hr
        except (TypeError, ValueError):
            hr_drop = None
    else:
        hr_drop = None
    return {
        "date": str(lap.start_time.date()),
        "epoch": int(lap.start_time.timestamp()),
        "distance": round(lap.distance_m, 1),
        "speed_ms": round(lap.avg_speed_ms or 0, 3),
        "hr_start": lap.trackpoints[0].hr if not suspicious_hr else None,
        "hr_avg": lap.hr_avg
        if not suspicious_hr and lap.hr_avg and 120 < lap.hr_avg < 180
        else None,
        "expected_hr_avg": round(expected_hr_avg, 1) if expected_hr_avg else None,
        "hr_max": lap.hr_max
        if not suspicious_hr and lap.hr_max and 140 < lap.hr_max < 190
        else None,
        "hr_drop": hr_drop if not suspicious_hr else None,
        "time": lap.total_time_s,
        "gps_pace": speed_to_pace(lap.avg_speed_ms or 0),
        "pace": speed_to_pace(pace or 0),
        "pace_ms": pace,  # Meters pr second
        "lon": np.nanmean(lons) if lons else None,
        "lat": np.nanmean(lats) if lats else None,
    }


def lap_centroid_dist(category: str, centroid_dict: dict) -> float:
    try:
        return distance.distance(
            tuple(LAP_CENTROIDS[category].values()),
            (centroid_dict["lon"], centroid_dict["lat"]),
        ).meters
    except (KeyError, ValueError):
        print("coordinates were None")
        return 1000000000000000000


async def analyze_tirsdag(directory: Path) -> pd.DataFrame:
    # Each row represents one lap. Metrics from the 60 seconds pause
    # can be included in the preceding lap.
    reader = activereader.Tcx.from_file((directory / "tcx").read_text(encoding="utf-8"))
    records: list[dict] = []
    order1000 = 0
    order500 = 0
    order200 = 0
    suspicious_hr = (directory / "suspicious_hr").is_file()
    for recovery_lap, lap in zip(
        [None, *reader.laps], [*reader.laps, None], strict=True
    ):
        if lap is None:
            continue
        centroid = lap_to_dict(lap)
        if (
            850 < lap.distance_m < 1150
            and 180 < lap.total_time_s < 270
            and lap_centroid_dist("tirsdag1000", centroid) < 4500
        ):
            order1000 = order1000 + 1

            if not (50 < recovery_lap.total_time_s < 70):
                verified_recovery_lap = None
            else:
                verified_recovery_lap = recovery_lap
            record = {
                "order": order1000,
                "category": "tirsdag1000",
                **lap_to_dict(
                    lap,
                    explicit_distance=1000,
                    suspicious_hr=suspicious_hr,
                    recovery_lap=verified_recovery_lap,
                ),
            }
            record["cat_centroid_dist"] = lap_centroid_dist("tirsdag1000", centroid)
            records.append(record)
        elif (
            400 < lap.distance_m < 600
            and 60 < lap.total_time_s < 120
            and lap_centroid_dist("tirsdag500", centroid) < 4000
        ):
            order500 = order500 + 1
            if not (50 < recovery_lap.total_time_s < 70):
                verified_recovery_lap = None
            else:
                verified_recovery_lap = recovery_lap
            record = {
                "order": order500,
                "category": "tirsdag500",
                **lap_to_dict(
                    lap, explicit_distance=500, recovery_lap=verified_recovery_lap
                ),
            }
            record["cat_centroid_dist"] = lap_centroid_dist("tirsdag500", centroid)
            records.append(record)
        if 150 < lap.distance_m < 250 and 25 < lap.total_time_s < 45:
            order200 = order200 + 1
            if not (35 < recovery_lap.total_time_s < 45):
                verified_recovery_lap = None
            else:
                verified_recovery_lap = recovery_lap
            record = {
                "order": order200,
                "category": "tirsdag200",
                **lap_to_dict(
                    lap, explicit_distance=200, recovery_lap=verified_recovery_lap
                ),
            }
            record["cat_centroid_dist"] = lap_centroid_dist("tirsdag200", centroid)
            records.append(record)
    return pd.DataFrame.from_records(records)


def make_commute_description(
    start_lat: float | None,
    start_lon: float | None,
    end_lat: float | None,
    end_lon: float | None,
    distance: float,
) -> dict:
    """Returns empty dict if this is not a commute"""
    if start_lat is None or start_lon is None or end_lat is None or end_lon is None:
        print("Can't recognize commutes, no coordinates")
        return {}
    start_coord = {"lat": start_lat, "lon": start_lon}
    end_coord = {"lat": end_lat, "lon": end_lon}
    updates = {}
    if (
        lap_centroid_dist("home", start_coord) < 200
        and lap_centroid_dist("work", end_coord) < 200
    ):
        updates["name"] = "Til jobb"
    if (
        lap_centroid_dist("work", start_coord) < 200
        and lap_centroid_dist("home", end_coord) < 200
    ):
        updates["name"] = "Hjem fra jobb"
    if "jobb" in updates.get("name", ""):
        updates["commute"] = True
        updates["hide_from_home"] = True
        if distance > 4500:
            updates["description"] = "Omvei"
        if distance > 7000:
            updates["description"] = "Lang omvei"
            updates["hide_from_home"] = False
    return updates


async def make_description_from_stravaactivity(data: dict) -> dict[str, str]:
    """The data argument is the json dictionary obtained from the Strava API call"""
    start_coord = {}
    if data.get("start_latlng") and len(data.get("start_latlng")) == 2:
        start_coord = {
            "lat": data.get("start_latlng")[0],
            "lon": data.get("start_latlng")[1],
        }
    end_coord = {}
    if data.get("end_latlng") and len(data.get("end_latlng")) == 2:
        end_coord = {
            "lat": data.get("end_latlng")[0],
            "lon": data.get("end_latlng")[1],
        }
    updates = {}
    print(f"{start_coord}")
    print(f"{end_coord}")
    updates.update(
        make_commute_description(
            start_coord.get("lat"),
            start_coord.get("lon"),
            end_coord.get("lat"),
            end_coord.get("lon"),
            data["distance"],
        )
    )
    return updates


async def make_description_from_tcx(directory: Path) -> dict[str, str]:  # noqa: PLR0911
    reader = activereader.Tcx.from_file((directory / "tcx").read_text(encoding="utf-8"))
    start_lat, start_lon, end_lat, end_lon = None, None, None, None
    for trackpoint in reader.trackpoints:
        if (start_lat := trackpoint.lat) and (start_lon := trackpoint.lon):
            break
    for trackpoint in reversed(list(reader.trackpoints)):
        if (end_lat := trackpoint.lat) and (end_lon := trackpoint.lon):
            break
    if commute := make_commute_description(
        start_lat, start_lon, end_lat, end_lon, reader.distance_m
    ):
        logger.info(f"Detected commute run {commute}")
        return commute
    d = datetime.datetime.fromisoformat(directory.name)
    if d.weekday() == TUESDAY and d.hour in {17, 18}:
        data = await analyze_tirsdag(directory)
        if data.empty:
            logger.warning("Muligens tirsdagsintervall, men klarte ikke analysere")
            return {}
        logger.info("Detected tirsdagsintervall")
        rows_1000 = data["category"] == "tirsdag1000"
        rows_500 = data["category"] == "tirsdag500"
        rows_200 = data["category"] == "tirsdag200"
        hr_cost = round(
            (data[rows_1000]["hr_avg"] - data[rows_1000]["expected_hr_avg"]).mean(),
            1,
        )
        if sum(rows_1000):
            startfart1000 = seconds_pr_km_to_pace(
                data[rows_1000]["time"].head(1).values[0]
            )
            sluttfart1000 = seconds_pr_km_to_pace(
                data[rows_1000]["time"].tail(1).values[0]
            )
            desc_1000 = (
                f"{startfart1000}->{sluttfart1000} på 1000 (pulskost {hr_cost}), "
            )
        else:
            desc_1000 = ""
        if sum(rows_500):
            startfart500 = seconds_pr_km_to_pace(
                data[rows_500]["time"].head(1).values[0] * 2
            )
            sluttfart500 = seconds_pr_km_to_pace(
                data[rows_500]["time"].tail(1).values[0] * 2
            )
            name_500 = f"{sum(rows_500)}x500m, "
            desc_500 = f"{startfart500}->{sluttfart500} på 500, "
        else:
            name_500 = ""
            desc_500 = ""
        if sum(rows_200):
            startfart200 = int(data[rows_200]["time"].head(1).values[0])
            sluttfart200 = int(data[rows_200]["time"].tail(1).values[0])
            desc_200 = f"{startfart200}->{sluttfart200}s på 200"
        else:
            desc_200 = ""
        return {
            "name": (
                f"BFG {sum(rows_1000)}x1000m, {name_500}{sum(rows_200)}x200m, 6x60m"
            ),
            "description": f"{desc_1000}{desc_500}{desc_200}. ",
            "visibility": "everyone",
            "private": "false",
        }
    if d.weekday() == THURSDAY and d.hour in {17, 18}:
        data = await analyze_torsdag(directory)
        if data.empty:
            logger.warning("Muligens torsdagsintervall, men klarte ikke analysere")
            return {}
        logger.info("Fant torsdagsintervall")
        rows_40s = data["category"] == "torsdag40s"
        rows_3000 = data["category"] == "torsdag3000"
        rows_200 = data["category"] == "torsdag200"
        if sum(rows_40s):
            meanlength40s = int(data[rows_40s]["distance"].mean())
            desc_40s = f"{meanlength40s}m pr 40s drag, "
        else:
            # (hvis noen andre har ropt f.eks., som 2025-02-06)
            desc_40s = ""
        if sum(rows_3000):
            hr_cost = round(
                (data[rows_3000]["hr_avg"] - data[rows_3000]["expected_hr_avg"]).mean(),
                1,
            )
            puls_str = ""  # f" (pulskostnad {hr_cost})" if hr_cost else ""
            desc_3000 = (
                seconds_pr_km_to_pace(data[rows_3000]["time"].values[0] / 3)
                + f" på 3000m{puls_str}, "
            )
        else:
            desc_3000 = ""
        if sum(rows_200):
            startfart200 = int(data[rows_200]["time"].head(1).values[0])
            sluttfart200 = int(data[rows_200]["time"].tail(1).values[0])
            desc_200 = f"{startfart200}->{sluttfart200}s på 200, "
        else:
            desc_200 = ""
        return {
            "name": (
                f"BFG {sum(rows_40s)}x40s, {'3000m, ' if sum(rows_3000) else ''}"
                f"{sum(rows_200)}x200m, 6x60m"
            ),
            "description": f"{desc_40s}{desc_3000}{desc_200}",
            "visibility": "everyone",
            "private": "false",
        }
    if d.weekday() == SATURDAY and d.hour in {8, 9}:
        data = await analyze_lordag(directory)
        if data.empty:
            logger.warning("Muligens lørdagsintervall, men klarte ikke analysere")
            return {}
        rows_lang = data["category"] == "siljulang"
        rows_bakkedrag = data["category"] == "siljubakkedrag"
        rows_400 = data["category"] == "silju400"
        rows_200 = data["category"] == "silju200"
        if sum(rows_lang):
            # _startfart_lang = seconds_pr_km_to_pace(sum
            #    data[rows_lang]["time"].head(1).values[0]
            # )
            # _sluttfart_lang = seconds_pr_km_to_pace(
            #    data[rows_lang]["time"].tail(1).values[0]
            # )
            langefarter = "-".join(
                [seconds_pr_km_to_pace(t) for t in data[rows_lang]["time"].values]
            )
            hr_cost_lang = round(
                (data[rows_lang]["hr_avg"] - data[rows_lang]["expected_hr_avg"]).mean(),
                1,
            )

            puls_str = ""  # f" (pulskostnad {hr_cost_lang})" if hr_cost_lang else ""
            desc_lang = f"{sum(rows_lang)} lange på {langefarter}{puls_str}, "
        else:
            desc_lang = ""
        if sum(rows_bakkedrag):
            startfartbakkedrag = int(data[rows_bakkedrag]["time"].head(1).values[0])
            sluttfartbakkedrag = int(data[rows_bakkedrag]["time"].tail(1).values[0])
            desc_bakkedrag = (
                f"{sum(rows_bakkedrag)} bakkedrag "
                f"{startfartbakkedrag}->{sluttfartbakkedrag}s, "
            )
        else:
            desc_bakkedrag = ""
        if sum(rows_400):
            startfart400 = int(data[rows_400]["time"].head(1).values[0])
            sluttfart400 = int(data[rows_400]["time"].tail(1).values[0])
            hr_cost_400 = round(
                (data[rows_400]["hr_avg"] - data[rows_400]["expected_hr_avg"]).mean(),
                1,
            )
            desc_400 = f"{sum(rows_400)}x400m {startfart400}->{sluttfart400}s,"
        else:
            desc_400 = ""
        if sum(rows_200):
            startfart200 = int(data[rows_200]["time"].head(1).values[0])
            sluttfart200 = int(data[rows_200]["time"].tail(1).values[0])
            desc_200 = f"{sum(rows_200)}x200m {startfart200}->{sluttfart200}s, "
        else:
            desc_200 = ""
        return {
            "name": "BFG Siljustøl" if sum(rows_400) else "BFG-lørdag",
            "description": f"{desc_lang}{desc_bakkedrag}{desc_400}{desc_200}6x60m. ",
            "visibility": "everyone",
            "private": "false",
        }


async def analyze_torsdag(directory: Path) -> pd.DataFrame:
    reader = activereader.Tcx.from_file((directory / "tcx").read_text(encoding="utf-8"))
    records: list[dict] = []
    order40s = 0
    order200 = 0
    found3000 = False
    found200 = False
    for lap in reader.laps:
        if (
            lap.total_time_s == 40
            and 100 < lap.distance_m < 250
            and not found3000
            and not found200
        ):
            order40s = order40s + 1
            record = {"order": order40s, "category": "torsdag40s", **lap_to_dict(lap)}
            records.append(record)
        elif 2800 < lap.distance_m < 3200 and 180 * 3 < lap.total_time_s < 260 * 3:
            record = {
                "order": 1,
                "category": "torsdag3000",
                **lap_to_dict(lap, explicit_distance=3000),
            }
            records.append(record)
            found3000 = True
        elif 180 < lap.distance_m < 214 and 28 < lap.total_time_s < 42:
            # WOWOW, plukker opp 40s-dragene,
            order200 = order200 + 1
            record = {
                "order": order200,
                "category": "torsdag200",
                **lap_to_dict(lap, explicit_distance=200),
            }
            records.append(record)
            found200 = True
    return pd.DataFrame.from_records(records)


async def analyze_potential_race(directory: Path) -> pd.DataFrame | None:
    reader = activereader.Tcx.from_file((directory / "tcx").read_text(encoding="utf-8"))
    if reader.activities[0].sport != "Running":
        return
    distance_km = reader.distance_m / 1000
    minutes_used = sum(lap.total_time_s for lap in reader.laps) / 60  # Avoids pauses
    if not distance_km:
        return
    min_pr_km = minutes_used / distance_km

    suspicious_hr = (directory / "suspicious_hr").is_file()

    category = distance = None
    if 41 < distance_km < 44 and 3 < min_pr_km < 4.2:
        category = "marathon"
        distance = 42195
    elif 20 < distance_km < 22.5 and 3 < min_pr_km < 3.8:
        category = "half-marathon"
        distance = 21098
    elif 9.8 < distance_km < 10.5 and 3 < min_pr_km < 3.6:
        category = "10k"
        distance = 10000
    elif 4.8 < distance_km < 5.2 and 3 < min_pr_km < 3.6:
        category = "5k"
        distance = 5000

    if category and distance:
        hrs = [point.hr for point in reader.trackpoints if point.hr is not None]
        record = {
            "category": category,
            "date": str(reader.trackpoints[0].time.date()),
            "epoch": int(reader.trackpoints[0].time.timestamp()),
            "distance": distance,
            "hr_avg": sum(hrs) / len(hrs) if not suspicious_hr else None,
            "hr_max": max(hrs) if not suspicious_hr else None,
            "time": minutes_used * 60,
            "pace": speed_to_pace(distance / minutes_used / 60),
            "speed_ms": float(distance) / (minutes_used * 60),
        }
        return pd.DataFrame.from_records([record])
    return None


async def analyze_lordag(directory: Path) -> pd.DataFrame:
    reader = activereader.Tcx.from_file((directory / "tcx").read_text(encoding="utf-8"))
    records: list[dict] = []
    ordersiljulang = 0
    orderbakkedrag = 0
    order400 = 0
    order200 = 0
    suspicious_hr = (directory / "suspicious_hr").is_file()
    for recovery_lap, lap in zip(
        [None, *reader.laps], [*reader.laps, None], strict=True
    ):
        if lap is None:
            continue
        lap_dict: dict = lap_to_dict(lap)
        if (
            7 * 60 + 45 < lap.total_time_s < 10 * 60
            and 2170 * 0.85 < lap.distance_m < 2170 * 1.15
            and "2024-09-21" not in str(lap.start_time.date())
        ):
            if not (50 < recovery_lap.total_time_s < 70):
                verified_recovery_lap = None
            else:
                verified_recovery_lap = recovery_lap
            # 2023-11-25 er BFG i tunnellen og treffes nesten
            # 2024-09-21 er oslo maraton og treffes :(
            # 2023-11-11 har en delt langrunde som kan detekteres ved summasjon
            ordersiljulang = ordersiljulang + 1
            record = {
                "order": ordersiljulang,
                "category": "siljulang",
                **lap_to_dict(
                    lap,
                    explicit_distance=2170,
                    suspicious_hr=suspicious_hr,
                    recovery_lap=verified_recovery_lap,
                ),
            }
            records.append(record)
        if (
            35 < lap.total_time_s < 60
            and lap_centroid_dist("siljubakkedrag", lap_dict) < 100
        ):
            orderbakkedrag += 1
            record = {
                "order": orderbakkedrag,
                "category": "siljubakkedrag",
                **lap_to_dict(lap, explicit_distance=175),
            }
            records.append(record)
        if 350 < lap.distance_m < 450 and 50 < lap.total_time_s < 90:
            order400 = order400 + 1
            record = {
                "order": order400,
                "category": "silju400",
                **lap_to_dict(lap, explicit_distance=400),
            }
            records.append(record)
        if 150 < lap.distance_m < 250 and 25 < lap.total_time_s < 45:
            order200 = order200 + 1
            record = {
                "order": order200,
                "category": "silju200",
                **lap_to_dict(lap, explicit_distance=200),
            }
            records.append(record)
    return pd.DataFrame.from_records(records)


async def describe():
    async def _print_desc(directory: Path):
        desc = await make_description_from_tcx(directory)
        if desc:
            print(
                f"{desc.get('name')}:    {directory.name}\n\t{desc.get('description')}"
            )

    for month_file in exercise_archive.archive_files(EXERCISE_DIR):
        month = month_file.name.removesuffix(".tar.gz")
        with exercise_archive.extracted_month(month, EXERCISE_DIR) as tmp:
            for directory in sorted(tmp.glob("20[23]*")):
                await _print_desc(directory)
    for directory in exercise_archive.live_exercises(EXERCISE_DIR):
        await _print_desc(directory)


async def analyze_all():
    dfs = []
    # Archived exercises were analyzed while live; only their cached results are
    # used, since the archive is read-only.
    for name, content in exercise_archive.iter_archived_files(
        "analyzed.pkl", EXERCISE_DIR
    ):
        await asyncio.sleep(0)
        dfs.append(pd.read_pickle(io.BytesIO(content)))
    for _dir in map(str, exercise_archive.live_exercises(EXERCISE_DIR)):
        print(_dir)
        cache_file = Path(_dir) / "analyzed.pkl"
        await asyncio.sleep(0)
        d = datetime.datetime.fromisoformat(Path(_dir).name)
        exercise_data: pd.DataFrame | None = None
        if cache_file.is_file():
            exercise_data = pd.read_pickle(cache_file)
            if (Path(_dir) / "suspicious_hr").is_file() and exercise_data.hr_avg.any():
                print(" - Newly flagged as suspicious, must reanalyze")
                exercise_data = None
        elif exercise_data is None:
            race_data = await analyze_potential_race(Path(_dir))
            if race_data is not None:
                exercise_data = race_data
                print(race_data)
            elif d.weekday() == TUESDAY and d.hour in {17, 18}:
                logger.info(f"Analyzing tirsdag {_dir}")
                exercise_data = await analyze_tirsdag(Path(_dir))
            elif d.weekday() == THURSDAY and d.hour in {17, 18}:
                logger.info(f"Analyzing torsdag {_dir}")
                exercise_data = await analyze_torsdag(Path(_dir))
            elif d.weekday() == SATURDAY and d.hour in {8, 9}:
                logger.info(f"Analyzing siljustøl {_dir}")
                exercise_data = await analyze_lordag(Path(_dir))
            if exercise_data is not None:
                exercise_data.to_pickle(cache_file)
        if exercise_data is not None:
            dfs.append(exercise_data)
    if dfs:
        data = pd.concat(dfs)
        data.to_csv(EXERCISE_DIR / "intervaller.csv")
    else:
        data = pd.read_csv(EXERCISE_DIR / "intervaller.csv")

    polar_nightly = pd.read_csv(EXERCISE_DIR / "polar_nightly.csv")
    polar_nightly["date"] = pd.to_datetime(polar_nightly["date"]).dt.normalize()
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()
    overlap_cols = data.columns.intersection(polar_nightly.columns).drop("date")
    data = data.drop(columns=overlap_cols)

    print(" ** Making Tuesday model")
    data, model = recompute_hr_model_features(
        data.merge(polar_nightly, on="date", how="left"),
        category="tirsdag1000",
        formula="hr_avg ~ pace_ms + hr_start + hr_14d",
    )
    print(model.summary())

    data.to_csv(EXERCISE_DIR / "intervaller.csv")
    data.to_sql(
        "intervaller",
        sqlite3.connect(str(EXERCISE_DIR / "intervaller.db")),
        index=False,
        if_exists="replace",
    )


def recompute_hr_model_features(
    data: pd.DataFrame,
    category: str,
    formula: str = "hr_avg ~ pace_ms + hr_start",
    model_name: str = "hr_model_b_v1",
    session_col: str = "date",
    min_train_rows: int = 20,
):
    """
    Refit HR model on all rows in `data` for one category, then recompute
    predictions/residuals for all applicable rows in that same dataframe.

    Parameters
    ----------
    data : pd.DataFrame
        Full historical dataframe.
    category : str
        Category to model, e.g. 'tirsdag1000'
    formula : str
        statsmodels formula
    model_name : str
        Label stored in output
    session_col : str
        Column identifying a session, usually 'date'
    min_train_rows : int
        Minimum rows required to fit model

    Returns
    -------
    out : pd.DataFrame
        DataFrame with model columns updated
    model : fitted statsmodels result or None
    """
    out = data.copy()

    string_cols_existing = [c for c in ["category", "date"] if c in out.columns]
    for col in string_cols_existing:
        out[col] = out[col].astype("string")

    # model metadata columns
    string_model_cols = [
        "hr_model_name",
        "hr_model_formula",
        "hr_model_category",
    ]
    for col in string_model_cols:
        if col not in out.columns:
            out[col] = pd.Series(pd.NA, index=out.index, dtype="string")
        else:
            out[col] = out[col].astype("string")

    # numeric model output columns
    numeric_model_cols = [
        "hr_model_pred",
        "hr_model_resid",
        "hr_model_abs_resid",
        "hr_model_r2",
        "hr_model_train_n",
        "hr_model_session_mean_resid",
        "hr_model_session_mean_abs_resid",
    ]
    for col in numeric_model_cols:
        if col not in out.columns:
            out[col] = np.nan

    # optional boolean flag
    if "hr_model_ok" not in out.columns:
        out["hr_model_ok"] = False

    # only rows of this category are modeled
    cat_mask = out["category"].eq(category)

    # columns required by model B
    needed = {"hr_avg", "pace_ms", "hr_start", "hr_drop"}
    formula_needs = set(
        formula.replace("~", "").replace("+", "").replace(":", " ").split()
    )
    needed = list(needed.union(formula_needs))
    print(needed)
    # We don't necessarily use hr_drop, but when we include it, we skip the first
    # rep and that gives a better fit.

    valid_mask = cat_mask & out[needed].notna().all(axis=1)

    fit_df = out.loc[valid_mask].copy()

    # Let us use 2025 and 2026 as baseline for the model:
    fit_df = fit_df[fit_df["date"].astype(str).str.contains(r"2025|2026", na=False)]

    if len(fit_df) < min_train_rows:
        return out, None

    model = smf.ols(formula, data=fit_df).fit()

    # predict for all valid rows in this category
    pred = model.predict(out.loc[valid_mask])

    out.loc[valid_mask, "hr_model_pred"] = pred
    out.loc[valid_mask, "hr_model_resid"] = out.loc[valid_mask, "hr_avg"] - pred
    out.loc[valid_mask, "hr_model_abs_resid"] = out.loc[
        valid_mask, "hr_model_resid"
    ].abs()
    out.loc[valid_mask, "hr_model_name"] = model_name
    out.loc[valid_mask, "hr_model_formula"] = formula
    out.loc[valid_mask, "hr_model_category"] = category
    out.loc[valid_mask, "hr_model_r2"] = model.rsquared
    out.loc[valid_mask, "hr_model_train_n"] = len(fit_df)

    # session-level summaries for this category
    if session_col in out.columns:
        sess = (
            out.loc[valid_mask]
            .groupby(session_col, as_index=False)
            .agg(
                hr_model_session_mean_resid=("hr_model_resid", "mean"),
                hr_model_session_mean_abs_resid=("hr_model_abs_resid", "mean"),
            )
        )

        # clear old values for this category before merging back
        out.loc[cat_mask, "hr_model_session_mean_resid"] = np.nan
        out.loc[cat_mask, "hr_model_session_mean_abs_resid"] = np.nan

        out = out.merge(sess, on=session_col, how="left", suffixes=("", "_new"))

        out.loc[cat_mask, "hr_model_session_mean_resid"] = out.loc[
            cat_mask, "hr_model_session_mean_resid_new"
        ]
        out.loc[cat_mask, "hr_model_session_mean_abs_resid"] = out.loc[
            cat_mask, "hr_model_session_mean_abs_resid_new"
        ]

        drop_cols = [
            c
            for c in [
                "hr_model_session_mean_resid_new",
                "hr_model_session_mean_abs_resid_new",
            ]
            if c in out.columns
        ]
        out = out.drop(columns=drop_cols)

    return out, model


async def main(pers=None, dryrun=False):
    if pers is None:
        dotenv.load_dotenv()
        pers = pyrotun.persist.PyrotunPersistence()
        await pers.ainit(["websession"])
    assert pers.websession is not None

    logger.info(f"Starting watching {EXERCISE_DIR} for exercise to analyze")
    async for changes in watchfiles.awatch(EXERCISE_DIR):
        # changes is set of tuples
        logger.info(f"Detected filesystem change: {changes}")
        dirnames = set()
        for change in changes:
            if exercise_archive.is_archive_path(change[1], EXERCISE_DIR):
                continue
            if Path(change[1]).name.endswith(".csv"):
                continue
            if Path(change[1]).name.endswith(".db"):
                continue
            if Path(change[1]).name == "analyzed.pkl":
                continue
            if Path(change[1]).name == "polar_dump":
                continue
            if Path(change[1]).is_dir():
                dirnames.add(Path(change[1]).absolute())
            if Path(change[1]).is_file():
                dirnames.add(Path(change[1]).parent.absolute())
        logger.info(f"Will process directories {dirnames}")
        # dirnames are timestamps
        interval_session_found = False
        for _dirname in dirnames:
            dirname = Path(_dirname)
            if not dirname.is_dir():
                dirname = dirname.parent
            try:
                date = datetime.datetime.fromisoformat(dirname.name)
            except ValueError:
                logger.warning(f"Skipping strange-looking directory {dirname}")
                continue

            if date.weekday() in {TUESDAY, THURSDAY} and date.hour == 18:
                interval_session_found = True
            if date.weekday() == SATURDAY and date.hour == 9:
                interval_session_found = True
        if interval_session_found:
            logger.info("Analyzing tcx for all intervals, ")
            await analyze_all()
            logger.info("Finished analyzing tcx for all intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    # asyncio.run(main())
    asyncio.run(analyze_all())
    # asyncio.run(describe())

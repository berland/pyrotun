import asyncio
import logging
import os
import pprint
import re
from pathlib import Path
from typing import Awaitable, List, Optional

import aiohttp
import socketio
import yaml

import pyrotun
import pyrotun.persist

# from websockets.datastructures import Headers


logger = pyrotun.getLogger(__name__)
logger.setLevel(logging.DEBUG)

SERVER = "sdk.iotiliti.cloud"
BASE_URL = f"https://{SERVER}/homely/"
CONFIG_FILE = "homelyopenhab.yml"

# The Homely account has several locations, each openHAB instance only
# handles the one whose name contains this string (the cabin service overrides it)
DEFAULT_LOCATION = "Råtun 40"


def _first_word(name: str) -> str:
    """Locations are matched on their first word, ignoring e.g. house number"""
    words = name.casefold().split()
    return words[0] if words else ""


async def _retry_delay(response, attempt: int) -> float:
    """Seconds to wait after a 429. The server states it every time and it
    varies, so read it from this response (Retry-After header or the message
    "Retry after 18s."), and only back off exponentially if it is missing."""
    header = response.headers.get("Retry-After")
    if header and header.isdigit():
        return int(header) + 1
    match = re.search(r"Retry after (\d+)s", await response.text())
    if match:
        return int(match.group(1)) + 1
    return 5 * 2**attempt


class HomelyConnection:
    def __init__(self, websession=None, message_handler: Optional[Awaitable] = None):
        self.websession = websession
        self.message_handler = message_handler
        self.access_token = None
        self.refresh_token = None
        self.location_ids: Optional[List[str]] = None
        self.location_names: dict = {}
        self.location_filter: str = DEFAULT_LOCATION
        self.device_names: dict = {}  # device id -> name, filled when polling

        self.config = None  # Defines the link to OpenHAB

        self.websocket_client = None
        self._close_websession_in_aclose = False

    async def ainit(self, websession=None):
        if websession is not None:
            self.websession = websession

        if self.websession is None:
            self.websession = aiohttp.ClientSession()
            self._close_websession_in_aclose = True

        if self.access_token is None:
            await self.acquire_token()
            asyncio.create_task(self.token_manager())

        if self.location_ids is None:
            await self.acquire_location_ids()

        if self.config is None:
            await self.acquire_config()

    async def aclose(self):
        logger.info("closing")

        if self._close_websession_in_aclose:
            await self.websession.close()

    async def acquire_config(self):
        config_file = Path(__file__).parent.parent / CONFIG_FILE
        if config_file.exists():
            self.config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        else:
            logger.warning(f"{CONFIG_FILE} not found, using dummy")
            # Example config
            self.config = [
                {
                    "name": "Røyksensor gang oppe",
                    "openhab_item": "Sensor_Gangoppe_taktemperatur",
                    "featurepath": "temperature/states/temperature/value",
                    "type": float,
                },
                {
                    "name": "Røyksensor gang oppe",
                    "openhab_item": "Sensor_Gangoppe_brann",
                    "featurepath": "alarm/states/fire/value",
                    "type": bool,
                },
            ]

    async def acquire_token(self) -> None:
        login_body = {
            "username": os.getenv("HOMELY_USER"),
            "password": os.getenv("HOMELY_PW"),
        }
        async with self.websession.post(
            BASE_URL + "oauth/token", json=login_body
        ) as resp:
            json_response = await resp.json()
            self.access_token = json_response["access_token"]
            self.refresh_token = json_response["refresh_token"]
            logger.info("Acquired homely token")

    async def token_manager(self) -> None:
        """Run as a task"""
        while True:
            await asyncio.sleep(1000)
            async with self.websession.post(
                BASE_URL + "oauth/refresh-token",
                json={"refresh_token": self.refresh_token},
            ) as resp:
                json_response = await resp.json()
                self.access_token = json_response["access_token"]
                self.refresh_token = json_response["refresh_token"]
                logger.info("Refreshed homely token")

    async def acquire_location_ids(self):
        async with self.websession.get(
            BASE_URL + "locations",
            headers={"Authorization": f"Bearer {self.access_token}"},
        ) as resp:
            locations = await resp.json()
            self.location_ids = [location["locationId"] for location in locations]
            self.location_names = {
                location["locationId"]: location.get("name", "").strip()
                for location in locations
            }

    def my_location_ids(self) -> List[str]:
        """Location ids for the location this instance is responsible for"""
        ids = [
            location_id
            for location_id in self.location_ids or []
            if _first_word(self.location_filter)
            == _first_word(self.location_names.get(location_id, ""))
        ]
        if not ids:
            logger.error(
                f"No homely location contains {self.location_filter!r}, "
                f"available: {list(self.location_names.values())}"
            )
        return ids

    async def get_data(self) -> List[dict]:
        logger.info("Polling for all homely data...")
        response = None
        data = []
        while self.location_ids is None:
            await asyncio.sleep(0.1)
        if not self.my_location_ids():
            return []
        while response is None or response.status == 401:
            for location_id in self.my_location_ids():
                for attempt in range(3):
                    response = await self.websession.get(
                        BASE_URL + f"home/{location_id}",
                        headers={"Authorization": f"Bearer {self.access_token}"},
                    )
                    if response.status != 429:
                        break
                    delay = await _retry_delay(response, attempt)
                    logger.warning(f"Homely rate limit, retrying in {delay}s")
                    await asyncio.sleep(delay)
                if response.status == 429:
                    logger.error(f"Homely rate limit for location {location_id}")
                elif response.status == 401:
                    logger.info("Need to reauthenticate with homely")
                    await asyncio.sleep(1)
                    await self.acquire_token()
                    await self.acquire_location_ids()
                else:
                    try:
                        jsondata = await response.json()
                        data.extend([jsondata])
                    except aiohttp.ContentTypeError as err:
                        text = await response.text()
                        if "502 Bad Gateway" not in text:  # Occurs once a day?
                            raise ValueError(
                                f"Got html data from homely: {text}"
                            ) from err

        return data

    async def run_websocket(self):
        """Connect to homely's socket.io server (one client per location)
        and dispatch events to message_handler. Returns when any of the
        connections is lost, so that a supervisor can reconnect with a
        fresh token."""
        while self.location_ids is None or self.access_token is None:
            await asyncio.sleep(0.1)

        lost = asyncio.Event()
        clients = []
        for location_id in self.my_location_ids():
            sio = socketio.AsyncClient(reconnection=False)

            @sio.event
            async def connect():
                logger.info("Connected to homely websocket server")

            @sio.event
            async def disconnect():
                logger.warning("Disconnected from homely websocket server")
                lost.set()

            @sio.on("event")
            async def on_message(data):
                try:
                    if self.message_handler is not None:
                        await self.message_handler(data)
                    else:
                        pprint.pprint(data)
                except Exception:  # noqa
                    logger.exception("Failed handling homely websocket message")

            url = (
                f"https://{SERVER}"
                f"?locationId={location_id}"
                f"&token=Bearer%20{self.access_token}"
            )
            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "locationId": location_id,
            }
            clients.append(sio)
            await sio.connect(url, headers=headers)

        try:
            await lost.wait()
        finally:
            for sio in clients:
                if sio.connected:
                    await sio.disconnect()

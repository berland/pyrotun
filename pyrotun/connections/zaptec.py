import asyncio
import datetime
import os
from typing import Any, Dict, List, Optional

import dotenv

import pyrotun

logger = pyrotun.getLogger(__name__)

dotenv.load_dotenv()

BASE_URL = "https://api.zaptec.com"
CMD_RESUME_CHARGING = 501
CMD_STOP_CHARGING = 502
SETTING_CURRENT_IN_MAXIMUM = 510


class ZaptecConnection:
    """Async client for the Zaptec cloud API (EV charger)."""

    def __init__(self, websession=None):
        self.websession = websession
        self.username: Optional[str] = None
        self.password: Optional[str] = None
        self.base_url = BASE_URL
        self.access_token: Optional[str] = None
        self.refresh_token: Optional[str] = None
        self.token_expiry: Optional[datetime.datetime] = None
        self.charger_id: Optional[str] = None
        self._token_lock = asyncio.Lock()
        self._token_retry_after: Optional[datetime.datetime] = None

    async def ainit(self, websession=None):
        if websession is not None:
            self.websession = websession
        self.username = os.getenv("ZAPTEC_USERNAME")
        self.password = os.getenv("ZAPTEC_PASSWORD")
        self.base_url = os.getenv("ZAPTEC_API_URL", BASE_URL).rstrip("/")
        self.charger_id = os.getenv("ZAPTEC_CHARGER_ID")
        if not self.username or not self.password:
            logger.error("ZAPTEC_USERNAME and ZAPTEC_PASSWORD must be set")

    async def _token_request(self, data: Dict[str, str]) -> bool:
        async with self.websession.post(
            f"{self.base_url}/oauth/token", data=data
        ) as response:
            if response.status != 200:
                # Back off so failing credentials or rate limiting are not hammered
                wait = int(response.headers.get("Retry-After", 0)) or (
                    900 if response.status == 429 else 300
                )
                self._token_retry_after = datetime.datetime.now() + (
                    datetime.timedelta(seconds=wait)
                )
                logger.error(
                    "Zaptec token request failed: %s (grant_type=%s, user=%s): %s",
                    response.status,
                    data.get("grant_type"),
                    self.username,
                    (await response.text())[:300],
                )
                return False
            token = await response.json()
        self._token_retry_after = None
        self.access_token = token["access_token"]
        self.refresh_token = token.get("refresh_token", self.refresh_token)
        expires_in = int(token.get("expires_in", 3600))
        self.token_expiry = datetime.datetime.now() + datetime.timedelta(
            seconds=expires_in - 60
        )
        return True

    async def ensure_token(self) -> bool:
        async with self._token_lock:
            if (
                self.access_token
                and self.token_expiry
                and datetime.datetime.now() < self.token_expiry
            ):
                return True
            if (
                self._token_retry_after
                and datetime.datetime.now() < self._token_retry_after
            ):
                return False
            if self.refresh_token and await self._token_request(
                {"grant_type": "refresh_token", "refresh_token": self.refresh_token}
            ):
                return True
            return await self._token_request(
                {
                    "grant_type": "password",
                    "username": self.username or "",
                    "password": self.password or "",
                }
            )

    async def _request(self, method: str, endpoint: str, **kwargs) -> Optional[Any]:
        if not await self.ensure_token():
            return None
        headers = {"Authorization": f"Bearer {self.access_token}"}
        for attempt in range(3):
            async with self.websession.request(
                method, f"{self.base_url}{endpoint}", headers=headers, **kwargs
            ) as response:
                if response.status == 429:
                    wait = int(response.headers.get("Retry-After", 2**attempt))
                    logger.warning("Zaptec rate limited, waiting %s s", wait)
                    await asyncio.sleep(wait)
                    continue
                if response.status >= 400:
                    logger.error(
                        "Zaptec request failed: %s %s -> %s",
                        method,
                        endpoint,
                        response.status,
                    )
                    return None
                if response.content_length == 0:
                    return {}
                return await response.json(content_type=None)
        return None

    async def acquire_chargers(self) -> List[Dict]:
        result = await self._request("GET", "/api/chargers")
        chargers = result.get("Data", []) if isinstance(result, dict) else result
        chargers = chargers or []
        if self.charger_id is None and chargers:
            self.charger_id = chargers[0]["Id"]
            logger.info("Using Zaptec charger %s", self.charger_id)
        return chargers

    async def get_state(self) -> Dict[int, str]:
        """Return the charger state as a dict from StateId to value."""
        if self.charger_id is None:
            await self.acquire_chargers()
        if self.charger_id is None:
            return {}
        result = await self._request("GET", f"/api/chargers/{self.charger_id}/state")
        if isinstance(result, dict):
            result = result.get("StateData", [])
        state: Dict[int, str] = {}
        for item in result or []:
            try:
                state_id = int(item.get("StateId"))
            except (TypeError, ValueError):
                continue
            value = item.get("ValueAsString")
            state[state_id] = item.get("Value") if value is None else value
        return state

    async def _send_command(self, command: int) -> bool:
        if self.charger_id is None:
            await self.acquire_chargers()
        result = await self._request(
            "POST", f"/api/chargers/{self.charger_id}/sendCommand/{command}"
        )
        return result is not None

    async def start_charging(self) -> bool:
        return await self._send_command(CMD_RESUME_CHARGING)

    async def stop_charging(self) -> bool:
        return await self._send_command(CMD_STOP_CHARGING)

    async def set_charge_current(self, current: float) -> bool:
        if self.charger_id is None:
            await self.acquire_chargers()
        result = await self._request(
            "POST",
            f"/api/chargers/{self.charger_id}/settings",
            json=[{"id": SETTING_CURRENT_IN_MAXIMUM, "value": current}],
        )
        return result is not None

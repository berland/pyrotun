import pytest

from pyrotun import tibberwatchdog


class FakeOpenHAB:
    def __init__(self, states, thing_ok=True):
        self.states = list(states)  # consumed one per get_item, last one repeats
        self.thing_ok = thing_ok
        self.thing_calls = []

    async def get_item(self, item_name):
        assert item_name == tibberwatchdog.LIVE_ITEM
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    async def set_thing_enabled(self, uid, enabled):
        self.thing_calls.append((uid, enabled))
        return self.thing_ok


class FakePers:
    def __init__(self, openhab):
        self.openhab = openhab


@pytest.fixture(autouse=True)
def pushes(monkeypatch):
    sent = []

    async def fake_push(message, title=""):
        sent.append((title, message))

    async def no_sleep(_):
        pass

    monkeypatch.setattr(tibberwatchdog, "send_pushover", fake_push)
    monkeypatch.setattr(tibberwatchdog.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(tibberwatchdog, "_undef_checks", 0)
    monkeypatch.setattr(tibberwatchdog, "_next_kick_allowed", float("-inf"))
    monkeypatch.setattr(tibberwatchdog, "_busy", False)
    return sent


@pytest.mark.asyncio
async def test_no_kick_for_short_undef_and_counter_resets():
    openhab = FakeOpenHAB(["UNDEF", "UNDEF", "1000 W", "UNDEF", "UNDEF"])
    pers = FakePers(openhab)
    for _ in range(5):
        assert await tibberwatchdog.kick_tibber_if_stale(pers) is False
    assert openhab.thing_calls == []


@pytest.mark.asyncio
async def test_restarts_thing_verifies_and_reports_success(pushes):
    # 3 undef minutes, then one still-undef poll while verifying, then live again
    openhab = FakeOpenHAB(["UNDEF", "UNDEF", "UNDEF", "UNDEF", "1200 W"])
    pers = FakePers(openhab)
    assert await tibberwatchdog.kick_tibber_if_stale(pers) is False
    assert await tibberwatchdog.kick_tibber_if_stale(pers) is False
    assert await tibberwatchdog.kick_tibber_if_stale(pers) is True
    assert openhab.thing_calls == [
        (tibberwatchdog.THING_UID, False),
        (tibberwatchdog.THING_UID, True),
    ]
    assert [title for title, _ in pushes] == ["Tibber-watchdog fikset det"]


@pytest.mark.asyncio
async def test_reports_failure_when_still_undef_and_backs_off(pushes):
    openhab = FakeOpenHAB(["UNDEF"])
    pers = FakePers(openhab)
    results = [await tibberwatchdog.kick_tibber_if_stale(pers) for _ in range(8)]
    assert results == [False] * 8
    # One attempt only: the later undef checks are inside the back-off period
    assert openhab.thing_calls.count((tibberwatchdog.THING_UID, False)) == 1
    assert [title for title, _ in pushes] == ["Tibber-watchdog feilet"]
    assert "fortsatt UNDEF" in pushes[0][1]


@pytest.mark.asyncio
async def test_reports_failure_when_thing_cannot_be_changed(pushes):
    openhab = FakeOpenHAB(["UNDEF"], thing_ok=False)
    pers = FakePers(openhab)
    for _ in range(3):
        await tibberwatchdog.kick_tibber_if_stale(pers)
    assert openhab.thing_calls == [(tibberwatchdog.THING_UID, False)]
    assert [title for title, _ in pushes] == ["Tibber-watchdog feilet"]
    assert "OPENHAB_TOKEN" in pushes[0][1]

import pytest

from pyrotun import enyaqcharging


class FakeOpenHAB:
    def __init__(self, command, power=0.0):
        self.items = {
            enyaqcharging.COMMAND_ITEM: command,
            enyaqcharging.POWER_ITEM: power,
        }
        self.set_calls = []

    async def get_item(self, item_name, datatype=str, backupvalue=None):
        return self.items[item_name]

    async def set_item(self, item_name, new_state, **_):
        self.set_calls.append((item_name, new_state))
        self.items[item_name] = new_state


class FakePers:
    def __init__(self, openhab):
        self.openhab = openhab


@pytest.fixture(autouse=True)
def skoda(monkeypatch):
    calls = {"stop": 0, "start": 0, "push": []}

    async def fake_with_skoda(action):
        if action is enyaqcharging._stop_charging:
            calls["stop"] += 1
        else:
            calls["start"] += 1
            if calls["start"] >= calls.get("done_after", 10**9):
                return True
        return False

    async def fake_push(message, title=""):
        calls["push"].append(title)

    async def no_sleep(_):
        pass

    monkeypatch.setattr(enyaqcharging, "_with_skoda", fake_with_skoda)
    monkeypatch.setattr(enyaqcharging, "send_pushover", fake_push)
    monkeypatch.setattr(enyaqcharging.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(enyaqcharging, "_busy", False)
    return calls


@pytest.mark.asyncio
async def test_stop_is_consumed_and_sent_to_the_car(skoda):
    openhab = FakeOpenHAB("STOP")
    await enyaqcharging.handle_command(FakePers(openhab))
    assert skoda["stop"] == 1
    assert skoda["start"] == 0
    assert openhab.set_calls == [(enyaqcharging.COMMAND_ITEM, "IDLE")]


@pytest.mark.asyncio
async def test_idle_does_nothing(skoda):
    openhab = FakeOpenHAB("IDLE")
    await enyaqcharging.handle_command(FakePers(openhab))
    assert skoda["stop"] == skoda["start"] == 0
    assert openhab.set_calls == []


@pytest.mark.asyncio
async def test_start_retries_until_the_car_is_done(skoda):
    skoda["done_after"] = 3
    await enyaqcharging.handle_command(FakePers(FakeOpenHAB("START")))
    assert skoda["start"] == 3
    assert skoda["push"] == []


@pytest.mark.asyncio
async def test_start_stops_when_power_is_drawn(skoda):
    await enyaqcharging.handle_command(FakePers(FakeOpenHAB("START", power=3600.0)))
    assert skoda["start"] == 0
    assert skoda["push"] == []


@pytest.mark.asyncio
async def test_start_gives_up_with_a_notification(skoda, monkeypatch):
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(enyaqcharging.time, "monotonic", lambda: next(clock))
    await enyaqcharging.handle_command(FakePers(FakeOpenHAB("START")))
    assert skoda["start"] > 1
    assert skoda["push"] == ["Elvatunet lader"]

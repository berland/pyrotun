import datetime

from pyrotun.zaptec_controller import FailsafeState, decide

T0 = datetime.datetime(2026, 12, 20, 12, 5, 0)
LIMIT = 9900


def test_stop_requires_consecutive_minutes():
    state = FailsafeState()
    assert decide(state, T0, 11000, LIMIT, 3, 7000) == "nothing"
    assert decide(state, T0, 11000, LIMIT, 3, 7000) == "stop"


def test_single_spike_resets_counter():
    state = FailsafeState()
    assert decide(state, T0, 11000, LIMIT, 3, 7000) == "nothing"
    assert decide(state, T0, 8000, LIMIT, 3, 7000) == "nothing"
    assert decide(state, T0, 11000, LIMIT, 3, 7000) == "nothing"


def test_limit_can_change_between_calls():
    state = FailsafeState()
    assert decide(state, T0, 11000, LIMIT, 3, 7000) == "nothing"
    # The tariff step moved up, 11000 is no longer over the limit
    assert decide(state, T0, 11000, 14950, 3, 7000) == "nothing"
    assert state.over_count == 0


def test_not_charging_never_stops():
    state = FailsafeState()
    for _ in range(3):
        assert decide(state, T0, 20000, LIMIT, 2, 0) == "nothing"


def test_nan_estimate_does_nothing():
    state = FailsafeState()
    assert decide(state, T0, float("nan"), LIMIT, 3, 7000) == "nothing"


def test_resume_after_delay_only_if_safe():
    state = FailsafeState(stopped_at=T0, charge_power_when_stopped_w=7000)
    early = T0 + datetime.timedelta(minutes=5)
    assert decide(state, early, 3000, LIMIT, 2, 0) == "nothing"
    # 12:25, 35 min left: 3000 + 7000 * 0.58 = 7083 < 9900
    later = T0 + datetime.timedelta(minutes=20)
    assert decide(state, later, 3000, LIMIT, 2, 0) == "resume"


def test_resume_blocked_when_projection_too_high():
    state = FailsafeState(stopped_at=T0, charge_power_when_stopped_w=7000)
    later = T0 + datetime.timedelta(minutes=20)
    assert decide(state, later, 8500, LIMIT, 2, 0) == "nothing"
    assert state.stopped_at is not None


def test_external_resume_clears_stop():
    state = FailsafeState(stopped_at=T0, charge_power_when_stopped_w=7000)
    assert decide(state, T0, 3000, LIMIT, 3, 7000) == "nothing"
    assert state.stopped_at is None

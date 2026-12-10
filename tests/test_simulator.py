"""Tests for simulator/mock_esp32.py (the firmware pump rules) and vision/demo_sequence.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "simulator"))
import demo_sequence as ds  # noqa: E402
import mock_esp32 as me  # noqa: E402

R = me.Rules()  # on_at 10, fresh 30 s, turbidity 15 %, min run 15 s


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- decide(): the firmware rule

@pytest.mark.parametrize("pump_on, count, age, turb, run_s, expected", [
    (False, 0, None, 0, 0, (False, "monitoring")),
    (False, 25, None, 0, 0, (False, "monitoring")),          # no count received yet
    (False, 9, 1, 0, 0, (False, "monitoring")),
    (False, 10, 1, 0, 0, (True, "particle count high")),
    (False, 10, 30, 0, 0, (True, "particle count high")),    # exactly 30 s old still counts
    (False, 15, 31, 0, 0, (False, "monitoring")),            # stale count is ignored
    (False, 2, 1, 15, 0, (True, "turbidity high")),
    (False, 2, 1, 14.9, 0, (False, "monitoring")),
    (True, 2, 1, 0, 14.9, (True, "minimum run time")),      # can't stop before 15 s
    (True, 2, 1, 0, 15, (False, "below threshold")),
    (True, 9, 1, 14, 40, (False, "below threshold")),        # both just under: OFF (no hysteresis band)
    (True, 12, 1, 0, 40, (True, "particle count high")),
])
def test_auto_rule(pump_on, count, age, turb, run_s, expected):
    assert me.decide(pump_on, "auto", count, age, turb, run_s, R) == expected


def test_manual_modes_override_everything():
    assert me.decide(False, "on", 0, None, 0, 0, R) == (True, "manual on")
    assert me.decide(True, "off", 50, 1, 90, 0, R) == (False, "manual off")


def test_invalid_rules_rejected():
    with pytest.raises(ValueError):
        me.Esp32State(me.Rules(on_at=0))
    with pytest.raises(ValueError):
        me.Esp32State(me.Rules(turbidity_pct=0))


# ---------------------------------------------------------------- state over time

def test_minimum_run_then_off_and_totals():
    clk = Clock()
    st = me.Esp32State(clock=clk)
    assert st.report(12)["pump"] == "ON"
    clk.t += 5
    s = st.report(1)
    assert s["pump"] == "ON" and s["reason"] == "minimum run time"
    clk.t += 10
    s = st.data()                     # the loop re-evaluates without a new count
    assert s["pump"] == "OFF" and s["reason"] == "below threshold"
    assert s["cycles"] == 1 and s["run_time_s"] == 15.0
    assert "pump OFF (below threshold)" in s["events"][0] and "pump ON (particle count high)" in s["events"][1]


def test_stale_count_lets_pump_stop():
    clk = Clock()
    st = me.Esp32State(clock=clk)
    st.report(20)
    clk.t += 20
    assert st.data()["pump"] == "ON"   # count 20 s old: still fresh
    clk.t += 11
    s = st.data()                      # 31 s old: ignored
    assert s["pump"] == "OFF" and s["count_age_s"] == 31.0


def test_turbidity_and_calibrate():
    clk = Clock()
    st = me.Esp32State(clock=clk)
    s = st.set_turbidity_drop(20)
    assert s["pump"] == "ON" and s["reason"] == "turbidity high" and s["turbidity_drop_pct"] == 20.0
    assert s["turbidity_v"] == pytest.approx(me.BOOT_V * 0.8, abs=1e-3)
    clk.t += 15
    s = st.calibrate()                 # current water becomes the new baseline -> drop 0
    assert s["turbidity_drop_pct"] == 0 and s["pump"] == "OFF"


# ---------------------------------------------------------------- HTTP API (same as firmware)

@pytest.fixture
def client():
    app = me.create_app(me.Esp32State())
    app.testing = True
    return app.test_client()


def test_count_endpoint_drives_pump(client):
    assert client.get("/count?n=5").get_json()["pump"] == "OFF"
    s = client.get("/count?n=12&src=demo").get_json()
    assert s["pump"] == "ON" and s["reason"] == "particle count high"
    assert s["source"] == "demo sequence (scripted)" and s["updates"] == 2 and len(s["history"]) == 2
    assert s["simulator"] is True and s["label"] == me.LABEL


def test_counter_request_format_is_accepted(client):
    """The counter sends exactly GET /count?n=<count> (hydroloop_counter.esp32_url)."""
    import hydroloop_counter as hc
    path = hc.esp32_url("127.0.0.1:5000", 11).split("127.0.0.1:5000")[1]
    s = client.get(path).get_json()
    assert s["count"] == 11 and s["pump"] == "ON" and s["source"] == "HydroLoop counter"


def test_mode_endpoint(client):
    assert client.get("/mode?m=on").get_json()["reason"] == "manual on"
    assert client.get("/mode?m=off").get_json()["pump"] == "OFF"
    s = client.get("/mode?m=auto").get_json()
    assert s["mode"] == "auto" and s["reason"] == "monitoring"  # already off, nothing above threshold
    assert client.get("/mode?m=fast").status_code == 400


def test_sim_calibrate_data_and_state(client):
    assert client.get("/sim?turbidity_drop=abc").status_code == 400
    assert client.get("/sim?turbidity_drop=150").status_code == 400
    assert client.get("/sim?turbidity_drop=16").get_json()["reason"] == "turbidity high"
    assert client.get("/calibrate").get_json()["turbidity_drop_pct"] == 0
    assert client.get("/data").get_json() == client.get("/state").get_json() | {}  # alias
    assert set(client.get("/data").get_json()["rules"]) == {"on_at", "fresh_s", "turbidity_pct", "min_run_s"}


def test_bad_count_reset_and_dashboard_label(client):
    assert client.get("/count?n=abc").status_code == 400
    client.get("/count?n=15")
    s = client.get("/reset").get_json()
    assert s["count"] == 0 and s["pump"] == "OFF" and s["history"] == [] and s["cycles"] == 0
    page = client.get("/").data
    assert b"ESP32 simulator" in page and me.LABEL.encode() in page


# ---------------------------------------------------------------- the scripted demo

def test_demo_sequence_turns_pump_on_then_off():
    """Played at 1 s per value, the scripted demo turns the pump ON once and OFF once."""
    seq, turb = ds.default_sequence(), ds.default_turbidity()
    assert len(turb) == len(seq) and max(turb) < R.turbidity_pct  # count, not turbidity, is the trigger
    clk = Clock()
    st = me.Esp32State(clock=clk)
    pumps = []
    for n, t in zip(seq, turb):
        st.set_turbidity_drop(t)
        pumps.append(st.report(n)["pump"])
        clk.t += 1
    changes = [p for i, p in enumerate(pumps) if p != (pumps[i - 1] if i else "OFF")]
    assert changes == ["ON", "OFF"]
    assert 40 <= len(seq) <= 58  # fits a ~60 s recording at 1 s per value
    assert ds.url_for("http://127.0.0.1:5000/", 7) == "http://127.0.0.1:5000/count?n=7&src=demo"

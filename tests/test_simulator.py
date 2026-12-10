"""Tests for simulator/mock_esp32.py and vision/demo_sequence.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "simulator"))
import demo_sequence as ds  # noqa: E402
import mock_esp32 as me  # noqa: E402


@pytest.mark.parametrize("pump_on, count, expected", [
    (False, 0, False), (False, 9, False), (False, 10, True), (False, 25, True),
    (True, 9, True), (True, 4, True), (True, 3, False), (True, 0, False),
])
def test_pump_rule_with_hysteresis(pump_on, count, expected):
    assert me.pump_next(pump_on, count, on_at=10, off_at=3) is expected


def test_off_must_be_below_on():
    with pytest.raises(ValueError):
        me.Esp32State(on_at=5, off_at=5)


@pytest.fixture
def client():
    app = me.create_app(me.Esp32State(on_at=10, off_at=3))
    app.testing = True
    return app.test_client()


def test_count_endpoint_drives_pump_and_logs_events(client):
    assert client.get("/count?n=5").get_json()["pump"] == "OFF"
    assert client.get("/count?n=12").get_json()["pump"] == "ON"
    assert client.get("/count?n=6").get_json()["pump"] == "ON"
    s = client.get("/count?n=2&src=demo").get_json()
    assert s["pump"] == "OFF" and s["count"] == 2 and s["updates"] == 4
    assert s["source"] == "demo sequence (scripted)"
    assert len(s["history"]) == 4 and len(s["events"]) == 2
    assert "pump OFF" in s["events"][0] and "pump ON" in s["events"][1]


def test_counter_request_format_is_accepted(client):
    """The counter sends exactly GET /count?n=<count> (hydroloop_counter.esp32_url)."""
    import hydroloop_counter as hc
    path = hc.esp32_url("127.0.0.1:5000", 11).split("127.0.0.1:5000")[1]
    s = client.get(path).get_json()
    assert s["count"] == 11 and s["pump"] == "ON" and s["source"] == "HydroLoop counter"


def test_bad_count_and_reset(client):
    assert client.get("/count?n=abc").status_code == 400
    client.get("/count?n=15")
    s = client.get("/reset").get_json()
    assert s["count"] == 0 and s["pump"] == "OFF" and s["history"] == []
    assert b"ESP32 simulator" in client.get("/").data


def test_demo_sequence_turns_pump_on_then_off():
    seq = ds.default_sequence()
    pump, changes = False, []
    for n in seq:
        new = me.pump_next(pump, n, 10, 3)
        if new != pump:
            changes.append("ON" if new else "OFF")
        pump = new
    assert changes == ["ON", "OFF"]
    assert 40 <= len(seq) <= 58  # fits a ~60 s recording at 1 s per value
    assert ds.url_for("http://127.0.0.1:5000/", 7) == "http://127.0.0.1:5000/count?n=7&src=demo"

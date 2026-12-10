"""The ESP32 firmware's pump rule (firmware/hydroloop_esp32/pump_logic.h) must match the simulator's.

pump_logic.h is plain C++, so it is compiled on this PC and fed the same inputs as
simulator/mock_esp32.decide(). Skipped when no C++ compiler is installed.
"""
import itertools
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware" / "hydroloop_esp32"
sys.path.insert(0, str(ROOT / "simulator"))
import mock_esp32 as me  # noqa: E402

CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler")


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    exe = tmp_path_factory.mktemp("fw") / "harness"
    subprocess.run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1",
                    str(ROOT / "tests" / "firmware_harness.cpp"), "-o", str(exe)], check=True)

    def run(lines: list[str]) -> list[str]:
        out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
        return out.stdout.splitlines()
    return run


def test_rules_defaults_match_simulator():
    h = (FW / "pump_logic.h").read_text()
    r = me.Rules()
    for name, val in (("on_at", r.on_at), ("fresh_s", r.fresh_s), ("turbidity_pct", r.turbidity_pct),
                      ("min_run_s", r.min_run_s)):
        assert f"{name} = {val:g}" in h.replace(".0f", "").replace("f;", ";"), name


def test_decide_matches_simulator_on_grid(harness):
    rules = me.Rules()
    cases = list(itertools.product(
        [False, True], ["auto", "on", "off"], [0, 9, 10, 25],
        [None, 0.0, 29.5, 30.0, 30.5], [0.0, 14.5, 15.0, 40.0], [0.0, 14.5, 15.0, 60.0]))
    lines = [f"{int(p)} {m} {c} {int(a is not None)} {a or 0} {t} {r}" for p, m, c, a, t, r in cases]
    got = harness(lines)
    assert len(got) == len(cases)
    for (p, m, c, a, t, r), line in zip(cases, got):
        on, reason = me.decide(p, m, c, a, t, r, rules)
        assert line == f"{int(on)} {reason}", (p, m, c, a, t, r)


def test_turbidity_drop_and_bad_mode(harness):
    got = harness(["drop 3000 2550", "drop 3000 3100", "drop 0 100", "0 fast 0 0 0 0 0"])
    assert got[0] == "15.0000"   # 15 % lower reading = cloudier water
    assert got[1] == "0.0000"    # clearer than baseline is not negative turbidity
    assert got[2] == "0.0000"    # no baseline: no turbidity trigger
    assert got[3] == "bad-mode"


def test_sketch_serves_the_simulator_api_and_reasons():
    ino = (FW / "hydroloop_esp32.ino").read_text()
    for path in ('"/"', '"/data"', '"/count"', '"/mode"', '"/calibrate"'):
        assert f"server.on({path}" in ino, path
    for key in ("count", "count_age_s", "turbidity_drop_pct", "turbidity_v", "baseline_v", "pump", "reason",
                "mode", "cycles", "run_time_s", "rules", "on_at", "source", "updates", "events"):
        assert f'\\"{key}\\":' in ino, key  # same JSON keys as the simulator's /data
    h = (FW / "pump_logic.h").read_text()
    for reason in ("monitoring", "particle count high", "turbidity high", "minimum run time",
                   "below threshold", "manual on", "manual off"):
        assert f'"{reason}"' in h, reason
    assert (FW / "secrets.h.example").exists() and "secrets.h" in (ROOT / ".gitignore").read_text()

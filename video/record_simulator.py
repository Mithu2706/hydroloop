"""Record the ESP32 simulator dashboard to captures/video/simulator.webm.

Starts simulator/mock_esp32.py, opens http://127.0.0.1:5000 in headless Chromium at 1920x1080 with
video recording on, runs vision/demo_sequence.py (scripted counts and turbidity: rise, hold, fall, so the pump
turns ON then OFF), records about --seconds, then stops only the processes this script started.

    python video/record_simulator.py
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
OUT = ROOT / "captures" / "video" / "simulator.webm"
HOST, PORT = "127.0.0.1", 5000
URL = f"http://{HOST}:{PORT}"


def server_up(timeout: float = 0.5) -> bool:
    try:
        return requests.get(f"{URL}/state", timeout=timeout).ok
    except requests.RequestException:
        return False


def stop(proc: subprocess.Popen | None, name: str) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        print(f"stopped {name} (pid {proc.pid})")


def record(seconds: float, out: Path) -> Path:
    from playwright.sync_api import sync_playwright

    if server_up():
        raise RuntimeError(f"something is already serving {URL}; stop it first (not started by this script)")
    server = seq = None
    tmp = out.parent / "_simulator_rec"
    try:
        server = subprocess.Popen([PY, str(ROOT / "simulator" / "mock_esp32.py"), "--port", str(PORT)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"started mock_esp32 (pid {server.pid})")
        for _ in range(50):
            if server_up():
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("mock_esp32 did not start")
        requests.get(f"{URL}/reset", timeout=2)

        shutil.rmtree(tmp, ignore_errors=True)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080},
                                      record_video_dir=str(tmp), record_video_size={"width": 1920, "height": 1080})
            page = ctx.new_page()
            page.goto(URL, wait_until="load")  # not networkidle: the dashboard polls /state continuously
            page.wait_for_selector("#chart text", timeout=10000)
            t0 = time.monotonic()
            time.sleep(3)
            seq = subprocess.Popen([PY, str(ROOT / "vision" / "demo_sequence.py"), "--esp32", f"{HOST}:{PORT}",
                                    "--no-reset", "--with-turbidity"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(f"started demo_sequence (pid {seq.pid})")
            lines = seq.stdout.read().splitlines()
            seq.wait()
            changes = [l for i, l in enumerate(lines) if i and l.split("pump ")[-1] != lines[i - 1].split("pump ")[-1]]
            print("pump changes:", *changes, sep="\n  ")
            time.sleep(max(0.0, seconds - (time.monotonic() - t0)))
            video = page.video
            ctx.close()  # finalises the video file
            src = Path(video.path())
            browser.close()
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), out)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return out
    finally:
        stop(seq, "demo_sequence")
        stop(server, "mock_esp32")
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=62.0, help="recording length (default 62)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    try:
        record(args.seconds, Path(args.out))
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

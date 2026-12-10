"""Send a scripted sequence of particle counts to the (mock) ESP32, for demos and videos.

The counts are SCRIPTED, not detected: they rise (polluted water arriving), hold, then fall
(the filter intercepting particles), so the pump visibly turns ON and then OFF.
Each value is sent as `GET /count?n=<count>&src=demo`, the same request the counter sends.
With --with-turbidity, a scripted turbidity drop that follows the count (peaking near 11 %, below the
15 % trigger) is also sent first as `GET /sim?turbidity_drop=<pct>` (the simulator only; a real ESP32 reads
its own sensor and has no /sim).

    python vision/demo_sequence.py                          # to the mock on 127.0.0.1:5000
    python vision/demo_sequence.py --esp32 192.168.4.1 --interval 0.5
"""
from __future__ import annotations

import argparse
import sys
import time

import requests

DEFAULT_HOST = "127.0.0.1:5000"


def default_sequence() -> list[int]:
    """~52 values: 0 -> 18 (rise), hold at 17-18, 18 -> 1 (fall), hold low."""
    rise = [round(i * 18 / 19) for i in range(20)]           # 0 ... 18
    hold = [18, 17, 18, 18, 17, 18, 17, 18]
    fall = [round(18 - i * 17 / 17) for i in range(1, 18)]   # 17 ... 1
    low = [1, 2, 1, 1, 0, 1, 1]
    return rise + hold + fall + low


def default_turbidity(sequence: list[int] | None = None) -> list[float]:
    """Scripted turbidity drop (% below baseline) that follows the count: about 0.62 % per particle."""
    return [round(n * 0.62, 1) for n in (sequence if sequence is not None else default_sequence())]


def url_for(host: str, n: int) -> str:
    host = host.strip().removeprefix("http://").removeprefix("https://").rstrip("/")
    return f"http://{host}/count?n={n}&src=demo"


def run(host: str, sequence: list[int], interval: float, reset: bool = True,
        turbidity: list[float] | None = None) -> int:
    base = host.strip().removeprefix("http://").removeprefix("https://").rstrip("/")
    if reset:
        try:
            requests.get(f"http://{base}/reset", timeout=2)
        except requests.RequestException:
            pass  # a real ESP32 has no /reset; that's fine
    errors = 0
    for i, n in enumerate(sequence):
        if turbidity is not None:
            try:
                requests.get(f"http://{base}/sim?turbidity_drop={turbidity[i]}", timeout=2)
            except requests.RequestException:
                pass  # only the simulator has /sim
        try:
            r = requests.get(url_for(host, n), timeout=2)
            pump = r.json().get("pump", "?") if r.ok else f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            pump = f"error: {type(e).__name__}"
            errors += 1
        print(f"[{i + 1:2d}/{len(sequence)}] count {n:2d} -> pump {pump}", flush=True)
        time.sleep(interval)
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--esp32", default=DEFAULT_HOST, help="host[:port] (default 127.0.0.1:5000)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between counts (default 1.0)")
    ap.add_argument("--no-reset", action="store_true", help="don't call /reset first")
    ap.add_argument("--with-turbidity", action="store_true",
                    help="also send a scripted turbidity drop via /sim (simulator only)")
    args = ap.parse_args(argv)
    seq = default_sequence()
    turb = default_turbidity(seq) if args.with_turbidity else None
    errors = run(args.esp32, seq, args.interval, reset=not args.no_reset, turbidity=turb)
    if errors:
        print(f"{errors} sends failed", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

"""Mock ESP32 for HydroLoop: a stand-in for the planned firmware until the hardware arrives.

It accepts the same request the counter sends to a real ESP32
(`GET /count?n=<count>`, see vision/hydroloop_counter.py) and applies the planned pump rule:

    pump turns ON  when count >= ON_AT  (default 10)
    pump turns OFF when count <= OFF_AT (default 3)
    in between, the pump keeps its current state (hysteresis, so it doesn't flicker)

A live dashboard is served at http://127.0.0.1:5000

    python simulator/mock_esp32.py
    python simulator/mock_esp32.py --on-at 12 --off-at 4 --port 5000

Endpoints
    GET /            dashboard
    GET /count?n=N   report a count (optional &src=demo); returns JSON state
    GET /state       JSON state (polled by the dashboard)
    GET /reset       clear history, pump OFF
"""
from __future__ import annotations

import argparse
import threading
import time
from collections import deque

from flask import Flask, jsonify, request

HISTORY = 90  # points kept for the chart


def pump_next(pump_on: bool, count: int, on_at: int, off_at: int) -> bool:
    """The planned firmware rule: ON at >= on_at, OFF at <= off_at, otherwise unchanged."""
    if count >= on_at:
        return True
    if count <= off_at:
        return False
    return pump_on


class Esp32State:
    def __init__(self, on_at: int = 10, off_at: int = 3):
        if off_at >= on_at:
            raise ValueError("off_at must be lower than on_at")
        self.on_at, self.off_at = on_at, off_at
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "lock", threading.Lock()):
            self.count = 0
            self.pump_on = False
            self.source = "-"
            self.updates = 0
            self.started = time.time()
            self.history: deque = deque(maxlen=HISTORY)
            self.events: deque = deque(maxlen=8)

    def report(self, n: int, source: str = "counter") -> dict:
        with self.lock:
            was_on = self.pump_on
            self.count = max(0, int(n))
            self.pump_on = pump_next(self.pump_on, self.count, self.on_at, self.off_at)
            self.source = source
            self.updates += 1
            t = round(time.time() - self.started, 1)
            self.history.append([t, self.count])
            if self.pump_on != was_on:
                self.events.appendleft(
                    f"{time.strftime('%H:%M:%S')}  pump {'ON' if self.pump_on else 'OFF'} (count {self.count})")
        return self.snapshot()

    def snapshot(self) -> dict:
        return {"count": self.count, "pump": "ON" if self.pump_on else "OFF", "on_at": self.on_at,
                "off_at": self.off_at, "source": self.source, "updates": self.updates,
                "history": list(self.history), "events": list(self.events)}


def create_app(state: Esp32State) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return DASHBOARD

    @app.get("/count")
    def count():
        try:
            n = int(request.args.get("n", ""))
        except ValueError:
            return jsonify({"error": "n must be an integer"}), 400
        src = "demo sequence (scripted)" if request.args.get("src") == "demo" else "HydroLoop counter"
        return jsonify(state.report(n, src))

    @app.get("/state")
    def get_state():
        return jsonify(state.snapshot())

    @app.get("/reset")
    def reset():
        state.reset()
        return jsonify(state.snapshot())

    return app


DASHBOARD = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>HydroLoop ESP32 simulator</title>
<style>
  :root { --bg:#0f1115; --card:#181b22; --line:#2a2f3a; --text:#f2f2f2; --muted:#9aa3b2;
          --blue:#338ced; --on:#0aac23; --off:#5a606b; --warn:#fbb315; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:Arial, Helvetica, sans-serif; }
  /* bottom padding keeps everything clear of the caption strip used in the video */
  .wrap { width:1920px; height:1080px; padding:48px 72px 140px; display:grid;
          grid-template-columns:560px 1fr; grid-template-rows:auto minmax(0, 1fr) auto; gap:26px; }
  header { grid-column:1 / 3; display:flex; justify-content:space-between; align-items:flex-end; }
  h1 { font-size:54px; margin:0; letter-spacing:.5px; }
  .tag { font-size:24px; color:var(--warn); border:2px solid var(--warn); padding:8px 18px; border-radius:10px; }
  .sub { font-size:26px; color:var(--muted); margin-top:10px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:20px; padding:26px 34px; min-height:0; }
  .label { font-size:24px; color:var(--muted); text-transform:uppercase; letter-spacing:2px; }
  .big { font-size:150px; font-weight:bold; line-height:1; margin:12px 0 4px; font-variant-numeric:tabular-nums; }
  .left { display:grid; grid-template-rows:1fr 1fr; gap:26px; min-height:0; }
  .pump { display:flex; align-items:center; gap:32px; margin-top:14px; }
  .dot { width:120px; height:120px; border-radius:50%; background:var(--off); transition:all .3s; }
  .dot.on { background:var(--on); box-shadow:0 0 60px rgba(10,172,35,.7); }
  .state { font-size:96px; font-weight:bold; }
  .rule { font-size:22px; color:var(--muted); margin-top:12px; }
  .chartcard { display:flex; flex-direction:column; }
  .chartcard svg { flex:1; width:100%; min-height:0; }
  svg text { font-family:Arial, Helvetica, sans-serif; }
  footer { grid-column:1 / 3; display:flex; gap:32px; }
  footer .card { flex:1; padding:16px 30px; }
  #events { font-size:22px; line-height:1.45; color:var(--text); min-height:64px; font-family:Consolas, monospace; }
  #meta { font-size:22px; color:var(--muted); line-height:1.45; }
</style></head>
<body><div class="wrap">
  <header>
    <div><h1>HydroLoop &middot; ESP32 simulator</h1>
      <div class="sub">Same <code>/count?n=</code> request the camera counter sends to the real ESP32</div></div>
    <div class="tag">SIMULATED &middot; hardware being sourced</div>
  </header>
  <div class="left">
    <div class="card"><div class="label">Suspected microplastics</div>
      <div class="big" id="count">0</div><div class="sub" id="src">source: -</div></div>
    <div class="card"><div class="label">Pump</div>
      <div class="pump"><div class="dot" id="dot"></div><div class="state" id="pump">OFF</div></div>
      <div class="rule" id="rule"></div></div>
  </div>
  <div class="card chartcard"><div class="label">Count over time</div>
    <svg id="chart" viewBox="0 0 1100 560" preserveAspectRatio="xMidYMid meet"></svg></div>
  <footer>
    <div class="card"><div class="label" style="font-size:20px">Pump events</div><div id="events">-</div></div>
    <div class="card" style="flex:.6"><div class="label" style="font-size:20px">Link</div><div id="meta">-</div></div>
  </footer>
</div>
<script>
const W = 1100, H = 560, L = 70, R = 20, T = 20, B = 50;
function draw(s) {
  const pts = s.history, svg = document.getElementById('chart');
  const ymax = Math.max(20, s.on_at + 5, ...pts.map(p => p[1])) ;
  const t0 = pts.length ? pts[0][0] : 0, t1 = pts.length ? Math.max(pts[pts.length-1][0], t0 + 30) : 30;
  const x = t => L + (t - t0) / (t1 - t0) * (W - L - R), y = v => T + (1 - v / ymax) * (H - T - B);
  let g = '';
  for (let v = 0; v <= ymax; v += 5)
    g += `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#2a2f3a"/>` +
         `<text x="${L-14}" y="${y(v)+8}" fill="#9aa3b2" font-size="22" text-anchor="end">${v}</text>`;
  const thr = (v, c, txt) => `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="${c}" stroke-width="2" stroke-dasharray="10 8"/>` +
         `<text x="${W-R-6}" y="${y(v)-10}" fill="${c}" font-size="22" text-anchor="end">${txt}</text>`;
  g += thr(s.on_at, '#0aac23', `pump ON at ${s.on_at}`) + thr(s.off_at, '#9aa3b2', `pump OFF at ${s.off_at}`);
  if (pts.length > 1) {
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(' ');
    g += `<path d="${d}" fill="none" stroke="#338ced" stroke-width="4" stroke-linejoin="round"/>`;
    const last = pts[pts.length-1];
    g += `<circle cx="${x(last[0])}" cy="${y(last[1])}" r="9" fill="#338ced" stroke="#181b22" stroke-width="3"/>`;
  }
  g += `<text x="${(L+W-R)/2}" y="${H-8}" fill="#9aa3b2" font-size="22" text-anchor="middle">seconds</text>`;
  svg.innerHTML = g;
}
async function tick() {
  try {
    const s = await (await fetch('/state')).json();
    document.getElementById('count').textContent = s.count;
    document.getElementById('src').textContent = 'source: ' + s.source;
    const on = s.pump === 'ON';
    document.getElementById('pump').textContent = s.pump;
    document.getElementById('pump').style.color = on ? '#0aac23' : '#f2f2f2';
    document.getElementById('dot').classList.toggle('on', on);
    document.getElementById('rule').textContent =
      `Rule: ON when count ≥ ${s.on_at} · OFF when count ≤ ${s.off_at} · otherwise keep state`;
    document.getElementById('events').innerHTML = s.events.length ? s.events.slice(0, 2).join('<br>') : 'no pump changes yet';
    document.getElementById('meta').innerHTML = `updates received: ${s.updates}<br>endpoint: /count?n=&lt;count&gt;`;
    draw(s);
  } catch (e) { document.getElementById('meta').textContent = 'simulator offline'; }
}
tick(); setInterval(tick, 250);
</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mock ESP32 for HydroLoop (simulated pump control)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--on-at", type=int, default=10, help="pump ON at this count or more (default 10)")
    ap.add_argument("--off-at", type=int, default=3, help="pump OFF at this count or fewer (default 3)")
    args = ap.parse_args(argv)
    app = create_app(Esp32State(args.on_at, args.off_at))
    print(f"mock ESP32 on http://{args.host}:{args.port}  (pump ON >= {args.on_at}, OFF <= {args.off_at})")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

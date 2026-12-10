"""SIMULATOR - mirrors ESP32 firmware logic. A stand-in for the HydroLoop v0 firmware until the hardware arrives.

It serves the same API the planned ESP32 firmware will serve and applies the same pump rules
(see hydro-chat.md, section 6 "ESP32 firmware"). Nothing here touches real hardware: the
turbidity reading is set by hand through /sim, and the pump is a value on a web page.

Auto mode (the firmware rule):
    pump ON  if  count >= ON_AT (default 10) and that count is fresher than FRESH_S (default 30 s)
             or  turbidity drop >= TURB_PCT (default 15 %) below the clean-water baseline
    once ON, the pump runs at least MIN_RUN_S (default 15 s), so it doesn't flicker
    pump OFF when both are below threshold (and the minimum run is over)
Manual modes: /mode?m=on and /mode?m=off override the rule; /mode?m=auto returns to it.

Reasons shown (as the firmware will report them): monitoring, particle count high, turbidity high,
minimum run time, below threshold, manual on, manual off.

    python simulator/mock_esp32.py
    python simulator/mock_esp32.py --on-at 12 --turbidity-pct 20 --min-run 10 --port 5000

Endpoints (same as the firmware)
    GET /                     dashboard
    GET /data                 JSON state
    GET /count?n=N            report a particle count (optional &src=demo); returns JSON state
    GET /mode?m=auto|on|off   pump mode
    GET /calibrate            take the current turbidity reading as the clean-water baseline
Simulator only
    GET /sim?turbidity_drop=P set the simulated turbidity drop, in % below baseline (0-100)
    GET /state                same as /data (kept for older scripts)
    GET /reset                clear everything, as if the board had just booted
"""
from __future__ import annotations

import argparse
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass

from flask import Flask, jsonify, request

LABEL = "SIMULATOR - mirrors ESP32 firmware logic"
HISTORY = 120     # points kept for the chart
BOOT_V = 3.0      # simulated clean-water sensor voltage at boot (after the 10k/20k divider)
MODES = ("auto", "on", "off")


@dataclass(frozen=True)
class Rules:
    on_at: int = 10            # particle count that turns the pump on
    fresh_s: float = 30.0      # counts older than this are ignored
    turbidity_pct: float = 15  # turbidity drop (% below baseline) that turns the pump on
    min_run_s: float = 15.0    # once on, run at least this long


def decide(pump_on: bool, mode: str, count: int, count_age_s: float | None,
           turbidity_drop_pct: float, run_s: float, rules: Rules) -> tuple[bool, str]:
    """The firmware's pump rule. Returns (pump_on, reason). Pure: no clock, no I/O.

    count_age_s is None when no count has been received yet; run_s is how long the pump has been on
    in its current run (ignored when it is off).
    """
    if mode == "on":
        return True, "manual on"
    if mode == "off":
        return False, "manual off"
    count_high = count_age_s is not None and count_age_s <= rules.fresh_s and count >= rules.on_at
    if count_high:
        return True, "particle count high"
    if turbidity_drop_pct >= rules.turbidity_pct:
        return True, "turbidity high"
    if pump_on and run_s < rules.min_run_s:
        return True, "minimum run time"
    if pump_on:
        return False, "below threshold"
    return False, "monitoring"


class Esp32State:
    """Everything the firmware keeps in memory. `clock` is injectable so tests control time."""

    def __init__(self, rules: Rules | None = None, clock=time.monotonic):
        self.rules = rules or Rules()
        if self.rules.on_at < 1 or not 0 < self.rules.turbidity_pct <= 100 or self.rules.min_run_s < 0:
            raise ValueError("on_at must be >= 1, turbidity_pct in (0, 100], min_run_s >= 0")
        self.clock = clock
        self.lock = threading.RLock()
        self.reset()

    # ---- inputs ---------------------------------------------------------------------------------
    def reset(self) -> None:
        with self.lock:
            self.started = self.clock()
            self.mode = "auto"
            self.count, self.count_at, self.source = 0, None, "-"
            self.baseline_v = self.reading_v = BOOT_V
            self.pump_on, self.reason = False, "monitoring"
            self.on_since, self.run_total_s, self.cycles = None, 0.0, 0
            self.updates = 0
            self.history: deque = deque(maxlen=HISTORY)
            self.events: deque = deque(maxlen=8)

    def report(self, n: int, source: str = "counter") -> dict:
        with self.lock:
            now = self.clock()
            self.count, self.count_at, self.source = max(0, int(n)), now, source
            self.updates += 1
            self._step(now)
            self.history.append([round(now - self.started, 1), self.count, round(self.turbidity_drop_pct, 1)])
            return self._snapshot(now)

    def set_mode(self, mode: str) -> dict:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        with self.lock:
            self.mode = mode
            return self.data()

    def set_turbidity_drop(self, pct: float) -> dict:
        if not 0 <= pct <= 100:
            raise ValueError("turbidity_drop must be 0-100")
        with self.lock:
            self.reading_v = self.baseline_v * (1 - pct / 100)
            return self.data()

    def calibrate(self) -> dict:
        with self.lock:
            self.baseline_v = self.reading_v
            return self.data()

    # ---- the control loop -----------------------------------------------------------------------
    @property
    def turbidity_drop_pct(self) -> float:
        return max(0.0, (self.baseline_v - self.reading_v) / self.baseline_v * 100) if self.baseline_v else 0.0

    def _step(self, now: float) -> None:
        """One pass of the firmware loop: re-evaluate the pump."""
        age = None if self.count_at is None else now - self.count_at
        run_s = now - self.on_since if self.pump_on and self.on_since is not None else 0.0
        on, reason = decide(self.pump_on, self.mode, self.count, age, self.turbidity_drop_pct, run_s, self.rules)
        if on and not self.pump_on:
            self.on_since, self.cycles = now, self.cycles + 1
        elif not on and self.pump_on:
            self.run_total_s += now - self.on_since
            self.on_since = None
        if on != self.pump_on:
            self.events.appendleft(f"{time.strftime('%H:%M:%S')}  pump {'ON' if on else 'OFF'} ({reason})")
        self.pump_on, self.reason = on, reason

    def data(self) -> dict:
        with self.lock:
            now = self.clock()
            self._step(now)
            return self._snapshot(now)

    def _snapshot(self, now: float) -> dict:
        run_time = self.run_total_s + (now - self.on_since if self.pump_on and self.on_since is not None else 0.0)
        return {
            "simulator": True, "label": LABEL,
            "count": self.count,
            "count_age_s": None if self.count_at is None else round(now - self.count_at, 1),
            "turbidity_drop_pct": round(self.turbidity_drop_pct, 1),
            "turbidity_v": round(self.reading_v, 3), "baseline_v": round(self.baseline_v, 3),
            "pump": "ON" if self.pump_on else "OFF", "reason": self.reason, "mode": self.mode,
            "cycles": self.cycles, "run_time_s": round(run_time, 1),
            "rules": asdict(self.rules), "on_at": self.rules.on_at,
            "source": self.source, "updates": self.updates,
            "history": list(self.history), "events": list(self.events),
        }

    # kept for older callers
    snapshot = data


def create_app(state: Esp32State) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return DASHBOARD

    @app.get("/data")
    @app.get("/state")
    def data():
        return jsonify(state.data())

    @app.get("/count")
    def count():
        try:
            n = int(request.args.get("n", ""))
        except ValueError:
            return jsonify({"error": "n must be an integer"}), 400
        src = "demo sequence (scripted)" if request.args.get("src") == "demo" else "HydroLoop counter"
        return jsonify(state.report(n, src))

    @app.get("/mode")
    def mode():
        try:
            return jsonify(state.set_mode(request.args.get("m", "")))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    @app.get("/calibrate")
    def calibrate():
        return jsonify(state.calibrate())

    @app.get("/sim")
    def sim():
        try:
            return jsonify(state.set_turbidity_drop(float(request.args.get("turbidity_drop", ""))))
        except ValueError as e:
            return jsonify({"error": f"turbidity_drop must be a number 0-100 ({e})"}), 400

    @app.get("/reset")
    def reset():
        state.reset()
        return jsonify(state.data())

    return app


DASHBOARD = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>HydroLoop ESP32 simulator</title>
<style>
  :root { --bg:#0f1115; --card:#181b22; --line:#2a2f3a; --text:#f2f2f2; --muted:#9aa3b2;
          --blue:#338ced; --on:#0aac23; --off:#5a606b; --warn:#fbb315; --turb:#c77dff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:Arial, Helvetica, sans-serif; }
  /* bottom padding keeps everything clear of the caption strip used in the video */
  .wrap { width:1920px; height:1080px; padding:40px 72px 140px; display:grid;
          grid-template-columns:600px 1fr; grid-template-rows:auto minmax(0, 1fr) auto; gap:22px; }
  header { grid-column:1 / 3; display:flex; justify-content:space-between; align-items:flex-end; }
  h1 { font-size:50px; margin:0; letter-spacing:.5px; }
  .tag { font-size:24px; color:var(--warn); border:2px solid var(--warn); padding:8px 18px; border-radius:10px; text-align:right; }
  .tag small { display:block; font-size:18px; color:var(--muted); margin-top:4px; }
  .sub { font-size:22px; color:var(--muted); margin-top:8px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:20px; padding:18px 30px; min-height:0; }
  .label { font-size:20px; color:var(--muted); text-transform:uppercase; letter-spacing:2px; }
  .row { display:flex; align-items:baseline; gap:24px; }
  .big { font-size:96px; font-weight:bold; line-height:1; margin:8px 0 2px; font-variant-numeric:tabular-nums; }
  .left { display:grid; grid-template-rows:1fr 1fr 1.25fr; gap:18px; min-height:0; }
  .pump { display:flex; align-items:center; gap:28px; margin-top:8px; }
  .dot { width:86px; height:86px; border-radius:50%; background:var(--off); transition:all .3s; }
  .dot.on { background:var(--on); box-shadow:0 0 50px rgba(10,172,35,.7); }
  .state { font-size:80px; font-weight:bold; }
  .reason { font-size:26px; color:var(--warn); }
  .rule { font-size:19px; color:var(--muted); margin-top:8px; line-height:1.4; }
  .chartcard { display:flex; flex-direction:column; }
  .chartcard svg { flex:1; width:100%; min-height:0; }
  .legend { font-size:20px; color:var(--muted); margin-top:4px; }
  .legend b { display:inline-block; width:28px; height:5px; vertical-align:middle; margin:0 8px 0 18px; }
  svg text { font-family:Arial, Helvetica, sans-serif; }
  footer { grid-column:1 / 3; display:flex; gap:28px; }
  footer .card { flex:1; padding:14px 28px; }
  #events { font-size:21px; line-height:1.45; color:var(--text); min-height:60px; font-family:Consolas, Menlo, monospace; }
  #meta { font-size:21px; color:var(--muted); line-height:1.45; }
</style></head>
<body><div class="wrap">
  <header>
    <div><h1>HydroLoop &middot; ESP32 simulator</h1>
      <div class="sub">Same API and pump rules as the planned ESP32 firmware &middot; no real hardware connected</div></div>
    <div class="tag">SIMULATOR - mirrors ESP32 firmware logic<small>hardware being sourced</small></div>
  </header>
  <div class="left">
    <div class="card"><div class="label">Suspected microplastics</div>
      <div class="row"><div class="big" id="count">0</div><div class="sub" id="src">source: -</div></div></div>
    <div class="card"><div class="label">Turbidity drop vs baseline (simulated)</div>
      <div class="row"><div class="big" id="turb" style="color:var(--turb)">0%</div><div class="sub" id="turbv">-</div></div></div>
    <div class="card"><div class="label">Pump &middot; <span id="mode">auto</span> mode</div>
      <div class="pump"><div class="dot" id="dot"></div><div><div class="state" id="pump">OFF</div>
        <div class="reason" id="reason">monitoring</div></div></div>
      <div class="rule" id="rule"></div></div>
  </div>
  <div class="card chartcard"><div class="label">Over time</div>
    <svg id="chart" viewBox="0 0 1100 560" preserveAspectRatio="xMidYMid meet"></svg>
    <div class="legend"><b style="background:#338ced"></b>particle count<b style="background:#c77dff"></b>turbidity drop %<b style="background:#0aac23;opacity:.35;height:14px"></b>pump on</div></div>
  <footer>
    <div class="card"><div class="label" style="font-size:18px">Pump events</div><div id="events">-</div></div>
    <div class="card" style="flex:.7"><div class="label" style="font-size:18px">Pump totals &middot; link</div><div id="meta">-</div></div>
  </footer>
</div>
<script>
const W = 1100, H = 560, L = 70, R = 20, T = 20, B = 50;
let onSpans = [], wasOn = false, spanStart = null;
function draw(s) {
  const pts = s.history, svg = document.getElementById('chart');
  const ymax = Math.max(20, s.on_at + 5, s.rules.turbidity_pct + 5, ...pts.map(p => Math.max(p[1], p[2])));
  const t0 = pts.length ? pts[0][0] : 0, t1 = pts.length ? Math.max(pts[pts.length-1][0], t0 + 30) : 30;
  const x = t => L + (Math.min(Math.max(t, t0), t1) - t0) / (t1 - t0) * (W - L - R), y = v => T + (1 - v / ymax) * (H - T - B);
  let g = '';
  for (const [a, b] of onSpans.concat(spanStart !== null ? [[spanStart, t1]] : []))
    g += `<rect x="${x(a)}" y="${T}" width="${Math.max(0, x(b) - x(a))}" height="${H-T-B}" fill="#0aac23" opacity=".14"/>`;
  for (let v = 0; v <= ymax; v += 5)
    g += `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#2a2f3a"/>` +
         `<text x="${L-14}" y="${y(v)+8}" fill="#9aa3b2" font-size="22" text-anchor="end">${v}</text>`;
  const thr = (v, c, txt) => `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="${c}" stroke-width="2" stroke-dasharray="10 8"/>` +
         `<text x="${W-R-6}" y="${y(v)-10}" fill="${c}" font-size="22" text-anchor="end">${txt}</text>`;
  g += thr(s.on_at, '#338ced', `count ON at ${s.on_at}`) + thr(s.rules.turbidity_pct, '#c77dff', `turbidity ON at ${s.rules.turbidity_pct}%`);
  const line = (k, c) => {
    if (pts.length < 2) return '';
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[k]).toFixed(1)}`).join(' ');
    const last = pts[pts.length-1];
    return `<path d="${d}" fill="none" stroke="${c}" stroke-width="4" stroke-linejoin="round"/>` +
           `<circle cx="${x(last[0])}" cy="${y(last[k])}" r="8" fill="${c}" stroke="#181b22" stroke-width="3"/>`;
  };
  g += line(2, '#c77dff') + line(1, '#338ced');
  g += `<text x="${(L+W-R)/2}" y="${H-8}" fill="#9aa3b2" font-size="22" text-anchor="middle">seconds</text>`;
  svg.innerHTML = g;
}
async function tick() {
  try {
    const s = await (await fetch('/data')).json();
    const on = s.pump === 'ON', tNow = s.history.length ? s.history[s.history.length-1][0] : 0;
    if (!s.history.length) { onSpans = []; spanStart = null; }
    if (on && !wasOn) spanStart = tNow;
    if (!on && wasOn && spanStart !== null) { onSpans.push([spanStart, tNow]); spanStart = null; }
    wasOn = on;
    document.getElementById('count').textContent = s.count;
    document.getElementById('src').textContent = 'source: ' + s.source;
    document.getElementById('turb').textContent = s.turbidity_drop_pct.toFixed(1) + '%';
    document.getElementById('turbv').textContent = `${s.turbidity_v.toFixed(2)} V (baseline ${s.baseline_v.toFixed(2)} V)`;
    document.getElementById('pump').textContent = s.pump;
    document.getElementById('pump').style.color = on ? '#0aac23' : '#f2f2f2';
    document.getElementById('dot').classList.toggle('on', on);
    document.getElementById('reason').textContent = s.reason;
    document.getElementById('mode').textContent = s.mode;
    const r = s.rules;
    document.getElementById('rule').innerHTML =
      `ON if count &ge; ${r.on_at} (fresher than ${r.fresh_s} s) or turbidity drop &ge; ${r.turbidity_pct}%<br>` +
      `runs at least ${r.min_run_s} s &middot; OFF when both are below threshold`;
    document.getElementById('events').innerHTML = s.events.length ? s.events.slice(0, 2).join('<br>') : 'no pump changes yet';
    document.getElementById('meta').innerHTML =
      `cycles: ${s.cycles} &middot; run time: ${s.run_time_s.toFixed(0)} s &middot; updates: ${s.updates}<br>endpoints: /data /count?n= /mode /calibrate`;
    draw(s);
  } catch (e) { document.getElementById('meta').textContent = 'simulator offline'; }
}
tick(); setInterval(tick, 250);
</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=LABEL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--on-at", type=int, default=10, help="pump ON at this particle count or more (default 10)")
    ap.add_argument("--fresh", type=float, default=30.0, help="ignore counts older than this, s (default 30)")
    ap.add_argument("--turbidity-pct", type=float, default=15.0,
                    help="pump ON at this turbidity drop below baseline, %% (default 15)")
    ap.add_argument("--min-run", type=float, default=15.0, help="minimum pump run once ON, s (default 15)")
    args = ap.parse_args(argv)
    rules = Rules(args.on_at, args.fresh, args.turbidity_pct, args.min_run)
    app = create_app(Esp32State(rules))
    print(f"{LABEL}\nhttp://{args.host}:{args.port}  rules: {rules}")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

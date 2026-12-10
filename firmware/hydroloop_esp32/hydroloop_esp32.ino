// HydroLoop v0 firmware for the ESP32 dev board.
//
// Reads the turbidity sensor, receives particle counts from the PC counter
// (vision/hydroloop_counter.py sends GET /count?n=<count> every 3 s) and switches the pump relay.
// The pump rule lives in pump_logic.h and is the same rule simulator/mock_esp32.py runs.
//
// Wiring (see firmware/README.md):
//   turbidity VCC -> VIN (5 V), GND -> GND
//   turbidity OUT -> 10k -> GPIO34, GPIO34 -> 20k -> GND   (divider: 4.5 V max -> 3.0 V at the pin)
//   relay IN -> GPIO26 (active LOW), relay VCC -> VIN, GND -> GND
//   pump + -> relay COM, relay NO -> pump supply +; common ground
//
// Endpoints (same as the simulator):
//   GET /                     dashboard (refreshes every 1 s)
//   GET /data                 JSON state
//   GET /count?n=N            report a particle count (optional &src=demo)
//   GET /mode?m=auto|on|off   pump mode
//   GET /calibrate            take the current turbidity reading as the clean-water baseline
//
// The clean-water baseline is taken at boot, so power it up with the sensor in CLEAN water,
// or call /calibrate once it is. Wi-Fi must be 2.4 GHz. If it can't join, the board starts its own
// access point (HydroLoop-ESP32, 192.168.4.1) and the pump rule keeps running either way.
//
// Build: Arduino IDE 2.x + "esp32 by Espressif Systems" board package, board "ESP32 Dev Module".
// Copy secrets.h.example to secrets.h and fill in your Wi-Fi first (secrets.h is git-ignored).

#include <WiFi.h>
#include <WebServer.h>

#include "pump_logic.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "Copy secrets.h.example to secrets.h (same folder) and fill in your Wi-Fi name and password."
#endif

using hydroloop::Decision;
using hydroloop::Mode;
using hydroloop::Rules;

// ---------------------------------------------------------------- pins and timing
constexpr int TURBIDITY_PIN = 34;        // ADC1 pin: works while Wi-Fi is on
constexpr int RELAY_PIN = 26;
constexpr bool RELAY_ACTIVE_LOW = true;
constexpr uint32_t LOOP_MS = 500;        // read turbidity and re-evaluate the pump every 500 ms
constexpr int ADC_SAMPLES = 32;          // readings averaged per turbidity sample
constexpr float SENSOR_MIN_MV = 200.0f;  // a baseline below this means the sensor is unplugged
constexpr uint32_t WIFI_TIMEOUT_MS = 15000;
constexpr const char* AP_SSID = "HydroLoop-ESP32";
constexpr int MAX_EVENTS = 8;

const Rules RULES;  // on_at 10, fresh 30 s, turbidity 15 %, min run 15 s (pump_logic.h)

// ---------------------------------------------------------------- state
WebServer server(80);

Mode mode = Mode::Auto;
int count = 0;
bool hasCount = false;
uint32_t countAtMs = 0;
String source = "-";
uint32_t updates = 0;

float baselineMv = 0, readingMv = 0;
bool sensorOk = false;

bool pumpOn = false;
const char* reason = "monitoring";
uint32_t onSinceMs = 0, runTotalMs = 0, cycles = 0;

String events[MAX_EVENTS];
int eventCount = 0;

bool stationMode = false;
uint32_t lastLoopMs = 0;

// ---------------------------------------------------------------- hardware
void setRelay(bool on) {
  digitalWrite(RELAY_PIN, (on ^ RELAY_ACTIVE_LOW) ? HIGH : LOW);
}

float readTurbidityMv() {
  uint32_t sum = 0;
  for (int i = 0; i < ADC_SAMPLES; ++i) sum += analogReadMilliVolts(TURBIDITY_PIN);
  return sum / float(ADC_SAMPLES);
}

float turbidityDrop() {
  return sensorOk ? hydroloop::turbidity_drop_pct(baselineMv, readingMv) : 0.0f;
}

void calibrate() {
  float total = 0;
  for (int i = 0; i < 8; ++i) { total += readTurbidityMv(); delay(20); }
  baselineMv = readingMv = total / 8;
  sensorOk = baselineMv >= SENSOR_MIN_MV;
  Serial.printf("baseline %.0f mV%s\n", baselineMv, sensorOk ? "" : "  (too low: sensor unplugged? turbidity trigger off)");
}

// ---------------------------------------------------------------- the control loop
void addEvent(const String& e) {
  for (int i = MAX_EVENTS - 1; i > 0; --i) events[i] = events[i - 1];  // newest first
  events[0] = e;
  if (eventCount < MAX_EVENTS) ++eventCount;
  Serial.println(e);
}

void step(uint32_t now) {
  const float ageS = (now - countAtMs) / 1000.0f;  // unsigned subtraction: safe across millis() wrap
  const float runS = pumpOn ? (now - onSinceMs) / 1000.0f : 0.0f;
  const Decision d = hydroloop::decide(pumpOn, mode, count, hasCount, ageS, turbidityDrop(), runS, RULES);
  if (d.on && !pumpOn) {
    onSinceMs = now;
    ++cycles;
  } else if (!d.on && pumpOn) {
    runTotalMs += now - onSinceMs;
  }
  if (d.on != pumpOn) {
    char buf[80];
    snprintf(buf, sizeof buf, "t=%lus  pump %s (%s)", (unsigned long)(now / 1000), d.on ? "ON" : "OFF", d.reason);
    addEvent(buf);
    setRelay(d.on);
  }
  pumpOn = d.on;
  reason = d.reason;
}

// ---------------------------------------------------------------- JSON
String jsonState(uint32_t now) {
  const uint32_t runMs = runTotalMs + (pumpOn ? now - onSinceMs : 0);
  String j;
  j.reserve(900);
  j += "{\"simulator\":false,\"label\":\"HydroLoop ESP32 v0\"";
  j += ",\"count\":" + String(count);
  j += ",\"count_age_s\":" + (hasCount ? String((now - countAtMs) / 1000.0f, 1) : String("null"));
  j += ",\"turbidity_drop_pct\":" + String(turbidityDrop(), 1);
  j += ",\"turbidity_v\":" + String(readingMv / 1000.0f, 3);
  j += ",\"baseline_v\":" + String(baselineMv / 1000.0f, 3);
  j += ",\"sensor_ok\":" + String(sensorOk ? "true" : "false");
  j += ",\"pump\":\"" + String(pumpOn ? "ON" : "OFF") + "\"";
  j += ",\"reason\":\"" + String(reason) + "\"";
  j += ",\"mode\":\"" + String(hydroloop::mode_name(mode)) + "\"";
  j += ",\"cycles\":" + String(cycles);
  j += ",\"run_time_s\":" + String(runMs / 1000.0f, 1);
  j += ",\"rules\":{\"on_at\":" + String(RULES.on_at) + ",\"fresh_s\":" + String(RULES.fresh_s, 1) +
       ",\"turbidity_pct\":" + String(RULES.turbidity_pct, 1) + ",\"min_run_s\":" + String(RULES.min_run_s, 1) + "}";
  j += ",\"on_at\":" + String(RULES.on_at);
  j += ",\"source\":\"" + source + "\"";
  j += ",\"updates\":" + String(updates);
  j += ",\"uptime_s\":" + String(now / 1000);
  j += ",\"wifi\":\"" + String(stationMode ? "station" : "access point") + "\"";
  j += ",\"ip\":\"" + (stationMode ? WiFi.localIP() : WiFi.softAPIP()).toString() + "\"";
  j += ",\"events\":[";
  for (int i = 0; i < eventCount; ++i) j += (i ? ",\"" : "\"") + events[i] + "\"";
  j += "]}";
  return j;
}

void sendState() {
  const uint32_t now = millis();
  step(now);
  server.send(200, "application/json", jsonState(now));
}

void sendError(const char* msg) {
  server.send(400, "application/json", String("{\"error\":\"") + msg + "\"}");
}

// True for an optional '-' followed by 1-6 digits.
bool parseInt(const String& s, int* out) {
  int i = (s.length() && s[0] == '-') ? 1 : 0;
  if (s.length() <= (unsigned)i || s.length() > (unsigned)i + 6) return false;
  for (unsigned k = i; k < s.length(); ++k) if (!isDigit(s[k])) return false;
  *out = s.toInt();
  return true;
}

// ---------------------------------------------------------------- HTTP handlers
void handleCount() {
  int n;
  if (!parseInt(server.arg("n"), &n)) return sendError("n must be an integer");
  count = n < 0 ? 0 : n;
  hasCount = true;
  countAtMs = millis();
  source = server.arg("src") == "demo" ? "demo sequence (scripted)" : "HydroLoop counter";
  ++updates;
  sendState();
}

void handleMode() {
  Mode m;
  if (!hydroloop::parse_mode(server.arg("m").c_str(), &m)) return sendError("mode must be auto, on or off");
  mode = m;
  sendState();
}

void handleCalibrate() {
  calibrate();
  sendState();
}

const char DASHBOARD[] PROGMEM = R"HTML(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HydroLoop ESP32</title><style>
body{margin:0;background:#0f1115;color:#f2f2f2;font-family:Arial,Helvetica,sans-serif}
.w{max-width:720px;margin:auto;padding:16px}h1{font-size:26px;margin:4px 0 14px}
.g{display:grid;grid-template-columns:1fr 1fr;gap:12px}.c{background:#181b22;border:1px solid #2a2f3a;border-radius:14px;padding:14px 18px}
.l{font-size:12px;color:#9aa3b2;text-transform:uppercase;letter-spacing:1.5px}.b{font-size:46px;font-weight:bold;margin-top:4px}
.on{color:#0aac23}.r{color:#fbb315;font-size:15px}.s{color:#9aa3b2;font-size:13px;line-height:1.5}
button{background:#2a2f3a;color:#f2f2f2;border:0;border-radius:8px;padding:9px 14px;margin:4px 6px 0 0;font-size:14px}
#ev{font-family:Menlo,Consolas,monospace;font-size:13px;line-height:1.5}
</style></head><body><div class="w"><h1>HydroLoop &middot; ESP32 v0</h1>
<div class="g">
<div class="c"><div class="l">Suspected microplastics</div><div class="b" id="count">-</div><div class="s" id="src"></div></div>
<div class="c"><div class="l">Turbidity sensor drop vs clean baseline</div><div class="b" id="turb">-</div><div class="s" id="volts"></div></div>
<div class="c"><div class="l">Pump &middot; <span id="mode"></span> mode</div><div class="b" id="pump">-</div><div class="r" id="reason"></div></div>
<div class="c"><div class="l">Totals</div><div class="s" id="tot"></div>
<button onclick="go('/mode?m=auto')">Auto</button><button onclick="go('/mode?m=on')">On</button><button onclick="go('/mode?m=off')">Off</button>
<button onclick="go('/calibrate')">Calibrate (clean water)</button></div>
</div>
<div class="c" style="margin-top:12px"><div class="l">Pump events</div><div id="ev">-</div></div>
<p class="s" id="rule"></p></div>
<script>
async function go(u){await fetch(u);tick()}
async function tick(){try{const s=await(await fetch('/data')).json();
count.textContent=s.count;src.textContent='source: '+s.source+(s.count_age_s===null?'':' · '+s.count_age_s+' s ago');
turb.textContent=s.sensor_ok?s.turbidity_drop_pct.toFixed(1)+'%':'no sensor';
volts.textContent=s.turbidity_v.toFixed(2)+' V (baseline '+s.baseline_v.toFixed(2)+' V)';
pump.textContent=s.pump;pump.className='b'+(s.pump==='ON'?' on':'');reason.textContent=s.reason;mode.textContent=s.mode;
tot.innerHTML='cycles: '+s.cycles+' · run time: '+s.run_time_s.toFixed(0)+' s<br>updates: '+s.updates+' · uptime: '+s.uptime_s+' s<br>'+s.wifi+' '+s.ip;
ev.innerHTML=s.events.length?s.events.join('<br>'):'no pump changes yet';const r=s.rules;
rule.textContent='Rule: ON if count ≥ '+r.on_at+' (fresher than '+r.fresh_s+' s) or turbidity drop ≥ '+r.turbidity_pct+'%; runs at least '+r.min_run_s+' s; OFF when both are below threshold.';
}catch(e){rule.textContent='connection lost'}}
tick();setInterval(tick,1000);
</script></body></html>)HTML";

// ---------------------------------------------------------------- setup / loop
void startWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("joining Wi-Fi \"%s\"", WIFI_SSID);
  const uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < WIFI_TIMEOUT_MS) { delay(250); Serial.print('.'); }
  stationMode = WiFi.status() == WL_CONNECTED;
  if (stationMode) {
    Serial.printf("\nconnected: http://%s\n", WiFi.localIP().toString().c_str());
    return;
  }
  WiFi.disconnect(true);
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.printf("\nno Wi-Fi: started access point \"%s\", http://%s\n", AP_SSID, WiFi.softAPIP().toString().c_str());
}

void setup() {
  digitalWrite(RELAY_PIN, RELAY_ACTIVE_LOW ? HIGH : LOW);  // pump OFF before the pin becomes an output
  pinMode(RELAY_PIN, OUTPUT);
  setRelay(false);
  Serial.begin(115200);
  delay(200);
  Serial.println("\nHydroLoop ESP32 v0");

  analogReadResolution(12);
  analogSetPinAttenuation(TURBIDITY_PIN, ADC_11db);
  delay(1500);  // let the turbidity sensor settle
  calibrate();  // assumes CLEAN water at boot; use /calibrate otherwise

  startWifi();
  server.on("/", [] { server.send_P(200, "text/html", DASHBOARD); });
  server.on("/data", sendState);
  server.on("/count", handleCount);
  server.on("/mode", handleMode);
  server.on("/calibrate", handleCalibrate);
  server.onNotFound([] { server.send(404, "application/json", "{\"error\":\"not found\"}"); });
  server.begin();
}

void loop() {
  server.handleClient();
  const uint32_t now = millis();
  if (now - lastLoopMs >= LOOP_MS) {
    lastLoopMs = now;
    readingMv = readTurbidityMv();
    step(now);
  }
}

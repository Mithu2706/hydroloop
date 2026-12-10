// HydroLoop v0 pump rule. Pure logic: no Arduino calls, no clock, so it also compiles on a PC.
//
// This is the same rule as decide() in simulator/mock_esp32.py; tests/test_firmware_logic.py
// compiles this header on the host and checks both give identical answers on a grid of inputs.
//
// Auto mode:
//   pump ON  if count >= on_at and the count is at most fresh_s old
//            or the turbidity sensor reads >= turbidity_pct below its clean-water baseline
//   once ON, the pump runs at least min_run_s
//   pump OFF when both are below threshold and the minimum run is over
// Manual modes "on" / "off" override the rule.
#pragma once

#include <stdint.h>

namespace hydroloop {

enum class Mode : uint8_t { Auto, On, Off };

struct Rules {
  int on_at = 10;              // particle count that turns the pump on
  float fresh_s = 30.0f;       // counts older than this are ignored
  float turbidity_pct = 15.0f; // sensor drop below baseline (%) that turns the pump on
  float min_run_s = 15.0f;     // once on, run at least this long
};

struct Decision {
  bool on;
  const char* reason;
};

// has_count is false until the first /count arrives; run_s is the length of the current run (ignored when off).
inline Decision decide(bool pump_on, Mode mode, int count, bool has_count, float count_age_s,
                       float turbidity_drop_pct, float run_s, const Rules& r) {
  if (mode == Mode::On) return {true, "manual on"};
  if (mode == Mode::Off) return {false, "manual off"};
  const bool count_high = has_count && count_age_s <= r.fresh_s && count >= r.on_at;
  if (count_high) return {true, "particle count high"};
  if (turbidity_drop_pct >= r.turbidity_pct) return {true, "turbidity high"};
  if (pump_on && run_s < r.min_run_s) return {true, "minimum run time"};
  if (pump_on) return {false, "below threshold"};
  return {false, "monitoring"};
}

// Cloudier water lowers the sensor's output voltage, so a *drop* in the reading means *more* turbidity.
inline float turbidity_drop_pct(float baseline_mv, float reading_mv) {
  if (baseline_mv <= 0.0f) return 0.0f;
  const float d = (baseline_mv - reading_mv) / baseline_mv * 100.0f;
  return d < 0.0f ? 0.0f : d;
}

inline const char* mode_name(Mode m) {
  return m == Mode::On ? "on" : m == Mode::Off ? "off" : "auto";
}

// Returns false (and leaves *out unchanged) for anything other than auto / on / off.
inline bool parse_mode(const char* s, Mode* out) {
  if (!s) return false;
  auto eq = [](const char* a, const char* b) {
    while (*a && *b && *a == *b) { ++a; ++b; }
    return *a == *b;
  };
  if (eq(s, "auto")) { *out = Mode::Auto; return true; }
  if (eq(s, "on")) { *out = Mode::On; return true; }
  if (eq(s, "off")) { *out = Mode::Off; return true; }
  return false;
}

}  // namespace hydroloop

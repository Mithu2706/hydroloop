// Host-side harness for firmware/hydroloop_esp32/pump_logic.h, driven by tests/test_firmware_logic.py.
// stdin, one case per line:  pump_on mode count has_count count_age_s turbidity_drop_pct run_s
//   (mode is auto | on | off). stdout, one line per case:  <0|1> <reason>
// A line starting with "drop" instead runs turbidity_drop_pct(baseline_mv, reading_mv) -> "%.4f".
#include <cstdio>
#include <cstring>

#include "../firmware/hydroloop_esp32/pump_logic.h"

int main() {
  char line[256];
  const hydroloop::Rules rules;
  while (std::fgets(line, sizeof line, stdin)) {
    float b, r;
    if (std::sscanf(line, "drop %f %f", &b, &r) == 2) {
      std::printf("%.4f\n", hydroloop::turbidity_drop_pct(b, r));
      continue;
    }
    int pump_on, count, has_count;
    char mode_s[16];
    float age, turb, run;
    if (std::sscanf(line, "%d %15s %d %d %f %f %f", &pump_on, mode_s, &count, &has_count, &age, &turb, &run) != 7)
      continue;
    hydroloop::Mode mode;
    if (!hydroloop::parse_mode(mode_s, &mode)) {
      std::printf("bad-mode\n");
      continue;
    }
    const auto d = hydroloop::decide(pump_on != 0, mode, count, has_count != 0, age, turb, run, rules);
    std::printf("%d %s\n", d.on ? 1 : 0, d.reason);
  }
  return 0;
}

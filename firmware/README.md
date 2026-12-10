# HydroLoop v0 ESP32 firmware

`hydroloop_esp32/` is an Arduino sketch for an ESP32 dev board. It reads the turbidity sensor, takes
particle counts from the PC counter over Wi-Fi, and switches the pump relay. It serves the same API and
uses the same pump rule as the simulator (`simulator/mock_esp32.py`), so anything that works with the
simulator works with the board.

> **Status:** compiles cleanly for **ESP32 Dev Module** (esp32 core 3.3.11, arduino-cli 1.6.0,
> `--warnings all`: 0 warnings; 71 % of flash, 14 % of RAM). **Not yet flashed to a board** (the hardware is
> being sourced). The pump rule (`pump_logic.h`) is plain C++ and is tested on the PC against the simulator
> by `tests/test_firmware_logic.py`. Until it has run on real hardware, call results "simulated".
>
> Compile check from the command line (needs `secrets.h`, see below):
> `arduino-cli compile --fqbn esp32:esp32:esp32 --warnings all firmware/hydroloop_esp32`

## Pump rule (auto mode)

- **ON** if the particle count is **≥ 10** and **at most 30 s old**, or the turbidity sensor reads
  **≥ 15 % below** its clean-water baseline (cloudier water → lower sensor voltage).
- Once on, the pump runs **at least 15 s**.
- **OFF** when both are below threshold and the minimum run is over.
- `/mode?m=on` and `/mode?m=off` override the rule; `/mode?m=auto` returns to it.

## Wiring

| From | To | Notes |
|---|---|---|
| Turbidity VCC | ESP32 **VIN** (5 V) | sensor needs 5 V |
| Turbidity GND | ESP32 GND | |
| Turbidity OUT | 10 kΩ → **GPIO34** | divider top |
| GPIO34 | 20 kΩ → GND | divider bottom: 4.5 V max → 3.0 V at the pin |
| Relay IN | **GPIO26** | relay is **active LOW** |
| Relay VCC / GND | VIN / GND | |
| Pump + | relay **COM** ← **NO** ← pump supply + | pump runs from its own battery/power bank |
| Pump − | pump supply − | **common ground** with the ESP32 |

Never power the pump from the ESP32's 3.3 V pin.

## Build and flash

1. Install **Arduino IDE 2.x**, then *Boards Manager* → **esp32 by Espressif Systems**.
   Install the **CP210x** or **CH340** USB driver if the board's port doesn't appear.
2. Copy `hydroloop_esp32/secrets.h.example` to `hydroloop_esp32/secrets.h` and fill in your
   **2.4 GHz** Wi-Fi name and password. `secrets.h` is git-ignored; never commit it.
3. Open `hydroloop_esp32/hydroloop_esp32.ino`, choose board **ESP32 Dev Module** and the port, and click
   **Upload**.
4. Open *Serial Monitor* at **115200** baud. It prints the clean-water baseline and the board's address,
   e.g. `connected: http://192.168.1.42`.

**Calibrate in clean water.** The baseline is taken at boot, so power up with the sensor in clean
water, or open `http://<board>/calibrate` once it is. A baseline under 0.2 V means the sensor is
unplugged: the turbidity trigger is then turned off (`"sensor_ok": false`).

If the board can't join Wi-Fi within 15 s it starts its own access point **HydroLoop-ESP32**
(password `AP_PASS` from `secrets.h`) at **192.168.4.1**. The pump rule keeps running either way.

## Use it

```
# check it answers
curl http://<board>/data
curl "http://<board>/count?n=12"

# run the camera counter against the real board instead of the simulator
python vision/hydroloop_counter.py --esp32 <board>

# play the scripted demo counts (the real board ignores the simulator-only /sim)
python vision/demo_sequence.py --esp32 <board>
```

The dashboard is at `http://<board>/`: count, turbidity drop, pump state and reason, cycles, run time,
and buttons for auto / on / off / calibrate.

## Endpoints

| Endpoint | Does |
|---|---|
| `GET /` | dashboard (refreshes every second) |
| `GET /data` | JSON state (same keys as the simulator, plus `sensor_ok`, `uptime_s`, `wifi`, `ip`) |
| `GET /count?n=N` | report a particle count; `&src=demo` marks scripted counts |
| `GET /mode?m=auto\|on\|off` | pump mode |
| `GET /calibrate` | current turbidity reading becomes the clean-water baseline |

## Changing the rule

Edit the defaults in `Rules` in `pump_logic.h` **and** `Rules` in `simulator/mock_esp32.py`, then run
`pytest -q`: `tests/test_firmware_logic.py` fails if the two disagree.

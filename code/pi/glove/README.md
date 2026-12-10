# pi/glove/

The opponent's sensor glove: a flex sensor on the index and the ring finger,
read by an ADS1115 ADC over I2C, and turned into rock / paper / scissors with a
confidence, a score per gesture and timestamps. Until the hardware arrives,
everything runs and is tested on a laptop with a fake glove (the dry run).
In the game it is off unless `main.py` is given `--glove fake` or `--glove live
--glove-pid p01`; then `pi/fusion.py` combines it with the camera
(`pi/control/README.md`, "Camera + glove"), or with `--vision off` it plays
alone. An MPU-6500 IMU on the hand is
read too (see [The IMU](#the-imu-mpu-6500)), and `pump.py` counts the arm pumps
in it to predict SHOOT (see [Arm pumps](#arm-pumps-pumppy)). With `main.py
--beats imu` (or `imu-fake` for a dry run), `imu_beats.py` makes those pumps the
game's beats and SHOOT, in place of the audio chant.

Files:
- `ads1115.py` – the register-level ADS1115 driver (smbus2 only), with a dry run
- `mpu6500.py` – the register-level MPU-6500 IMU driver (smbus2 only), with a
  dry run, and `FakeMPU6500`: lies still, optionally with an arm pump on one axis
- `pump.py` – `PumpCounter`: counts arm pumps from accel y and predicts SHOOT
  after the third (standard library only)
- `imu_beats.py` – `ImuBeats`: the game's beat source for `main.py --beats imu`.
  It reads the IMU at 200 Hz in a thread named "imu" and gives the audio's
  events: beats 1–3 from the pumps, then SHOOT from a 4th dip, or from a wrist
  twist (gyro above 300 deg/s) 0.25–0.9 s after dip 3, never confirmed before
  the predicted SHOOT
- `beckon.py` – the duel's challenge (`main.py --start duel`): `PalmUp` (the IMU's
  accel within 35 degrees of the calibrated palm-up vector, held 0.3 s),
  `Beckon` (while the palm is up, both flex channels bent above 0.6 then open
  below 0.3, twice within 2.5 s; a curl counts once) and `Challenge`, both on the
  newest IMU sample and glove reading. The palm vectors come from
  `tools/calibrate_palm.py`, saved with the finger calibration
- `fake_glove.py` – `FakeGlove`: plays paper → rock → scissors … with 100–200 ms
  ramps and a little noise, and can fake a fault; the same `read_volts()` as the driver
- `flex.py` – the logic: calibration, bend, hysteresis, shape, confidence,
  scores, hold time, faults, and `Glove`, the background sampler with `latest()`
- `tools/glove_live.py` – calibrate a person, and the live view
- `tools/imu_live.py` – the IMU's live view and log
- `tools/pump_eval.py` – replays IMU logs through `PumpCounter` and scores it
- `tests/test_glove.py` – all of the above, on a pretend bus and a pretend clock
  (`tests/test_mpu6500.py`, `tests/test_pump.py` and `tests/test_imu_beats.py`
  for the IMU)

## Wiring

ADS1115 at address 0x48 (ADDR to GND), on I2C bus 1 for now (`/dev/i2c-1`:
GPIO2 SDA, GPIO3 SCL), shared with the PCA9685 at 0x40. The bus is a parameter
(`--bus N`, `ADS1115(bus=N)`), since the glove will move to its own bus later.
`i2cdetect -y 1` should list `48`.

| ADS1115 pin | Goes to |
|---|---|
| VDD | Pi 3.3 V |
| GND | Pi GND, and the bottom of both 47k resistors |
| SCL | GPIO3 (SCL) |
| SDA | GPIO2 (SDA) |
| ADDR | GND → address 0x48 |
| A0 | index finger: its divider's middle node |
| A1 | ring finger: its divider's middle node |
| A2, A3, ALERT | not connected |

Each finger is a voltage divider:

    3.3 V ── flex sensor ──┬── 47k ── GND
                           └── A0 (index) or A1 (ring)

| Finger | Flex sensor | Volts at A0/A1 |
|---|---|---|
| straight | ~25k | 3.3 × 47 / (47 + 25) ≈ 2.15 V |
| bent (fist) | ~60–110k | ~1.45–0.99 V, ~1.1 V typical |
| sensor disconnected | open circuit | 0 V: the 47k pulls it down → **fault** below 0.3 V |
| 47k missing | – | ~3.3 V: nothing pulls it down → **fault** above 3.1 V |

The voltage falls as the finger bends, but nothing relies on that: the
calibration works whichever way it moves. Power the ADS1115 from 3.3 V: an
input must never go above VDD + 0.3 V. The ±4.096 V range is the smallest that
covers 0–3.3 V (125 µV per count).

**How a sample is read.** Single-shot conversions at 860 samples/s, A0 then A1:
write the config register (the input, ±4.096 V, single-shot, 860 SPS,
comparator off, "start"), wait one conversion (1.16 ms), check the "done" bit,
read the 16-bit result. One sample = both fingers, so `rate_hz` is the rate
*per finger*. Each finger takes ~2.6 ms on a 100 kHz bus (the Pi's default),
so expect roughly **190 Hz per finger**, or ~300 Hz at 400 kHz. These are
estimates from the bus timing: measure it (below).

**Dry run.** Without smbus2 or `/dev/i2c-<bus>` (a laptop), or with `--dry-run`,
the tools use `FakeGlove` instead of the chip. On a Pi where nothing answers at
0x48 it stops with "ADS1115 not found at 0x48 on bus 1: check
SDA/SCL/VDD/GND/ADDR", unless `--dry-run` was passed.

## Calibrate (once per person, and after refitting the glove)

From the repo root, with the venv active:

    python tools/glove_live.py calibrate --pid p01

It asks for an open hand (fingers straight), then a fist; press Enter, keep
still, and it records each for 2 s (`glove_calib_s`) and keeps each finger's
median. It prints the volts, the spread (how much the hand moved) and which way
each finger's voltage goes, and refuses if a finger reads as a fault or changed
less than 0.2 V (`glove_min_span_v`). Saved to `data/glove_calib/p01.json`
(the participant IDs match `tools/record_pi.py`). Like the recordings, it stays
out of git (`data/` is ignored).

## Live view

    python tools/glove_live.py live --pid p01                 # Ctrl+C to stop
    python tools/glove_live.py live --pid p01 --log run.csv   # also log every sample
    python tools/glove_live.py --dry-run                      # the fake glove, no --pid needed
    python tools/glove_live.py --dry-run --fault              # its ring sensor drops out for 2 s in every 6 s

A new line 5 times a second, the most important part first (these are from the
dry run):

    scissors conf 0.77 DECIDED  | r0.08 p0.11 s0.81 | 322 Hz | index 2.053 V   9% straight | ring 1.222 V  88% bent
    rock     conf 0.85   87 ms  | r0.88 p0.03 s0.09 | 320 Hz | index 1.177 V  93% bent     | ring 1.180 V  92% bent
    paper    conf 0.05 not held | r0.29 p0.37 s0.34 | 317 Hz | index 1.685 V  44% straight | ring 1.650 V  48% straight
    fault    conf 0.00 not held | r0.33 p0.33 s0.33 | 318 Hz | index 1.219 V  89% bent     | ring FAULT 0.02 V < 0.3 V: sensor disconnected?

The shape and its confidence; `DECIDED`, or how long the shape has been held so
far (with confidence ≥ `glove_min_conf`), or `not held` (confidence too low, e.g.
the third line: on the way to rock, still paper by hysteresis; or unknown, or a
fault); the scores; the measured sample rate per finger; each finger's volts,
bend and state (or `FAULT` and why). `--redraw` redraws one line 20 times a
second instead (it can pile up in some terminals, e.g. PowerShell). `--bus N`
picks the I2C bus; `--seconds N` stops after N s.

**The log** (`--log`): one row per sample, written by the sampler thread.

| Column | Meaning |
|---|---|
| `t_ns` | `time.monotonic_ns()` when the sample was complete (A0 is read ~1.5–2.6 ms before A1) |
| `index_v`, `ring_v` | the volts |
| `index_bend`, `ring_bend` | 0 = open hand .. 1 = fist (empty if faulty) |
| `index_state`, `ring_state` | bent / straight (empty if faulty) |
| `shape`, `confidence` | rock, paper, scissors, unknown or fault; 0..1 |
| `p_rock`, `p_paper`, `p_scissors` | the scores, summing to 1 |
| `shape_since_ns` | the first sample of this shape (for lead-time analysis) |
| `held_since_ns` | the first sample of the current hold: this shape with confidence ≥ `glove_min_conf` (empty while not held) |
| `decided_ns` | when it had held long enough (empty until then, and again whenever the hold restarts) |
| `index_fault`, `ring_fault` | why that finger looks broken (empty if fine) |

## What flex.py does, sample by sample

| Step | Rule (settings in `pi/config.py`, "The sensor glove") |
|---|---|
| Fault | below `glove_fault_low_v` (0.3 V) or above `glove_fault_high_v` (3.1 V); an I2C error is a fault on both fingers |
| Bend | (volts − open) / (fist − open), clamped to 0..1 |
| Finger | bent above `glove_bent_above` (0.6), straight below `glove_straight_below` (0.4), unchanged in between |
| Shape | see below |
| Confidence | each finger: 0 at the midpoint (0.5), 1 fully open or closed; the less clear finger counts |
| Scores | the fingers treated as independent: rock = p(index bent) × p(ring bent), and so on; the share of "unknown" is split equally |
| Decided | the same shape, with confidence ≥ `glove_min_conf` (0.3), on every sample for `glove_hold_ms` (25), or `glove_rock_hold_ms` (100) for rock: every throw starts as the pumping fist, as for the camera. If the confidence drops below `glove_min_conf` (a finger near the middle is on its way somewhere), the hold restarts and `decided` goes back to False until the shape has held again |

| Index | Ring | Shape |
|---|---|---|
| straight | straight | paper |
| straight | bent | scissors |
| bent | bent | rock |
| bent | straight | unknown (never decided) |
| any finger faulty | | fault: confidence 0, every score 1/3 (never decided) |

**Known gap: one finger leading the other by a lot.** Going from paper to rock
with the ring finger ahead, the glove passes through scissors (index straight,
ring bent). The confidence check stops that being decided while the fingers
are near the middle, which covers a ring lead of up to ~40 ms. But with a lead
of ~80 ms the ring has finished bending before the index has moved much: for
up to ~54 ms the glove sees a clear, confident scissors, and decides it (in
19 of 20 runs of the fake glove). The same can happen in the game going from
the pumping fist to paper with the index ahead. `tests/test_glove.py` keeps
this as an expected failure until it's fixed. Measure how far real fingers lead
each other first (a `--log` file has both bends on every sample).

From code (from `pi/`):

```python
from glove.ads1115 import ADS1115
from glove.flex import Glove, load_calibration

glove = Glove(ADS1115(bus=1), load_calibration("p01"))
glove.start()          # samples in a background thread
r = glove.latest()     # the newest GloveReading (None before the first); never waits
r.shape, r.confidence, r.scores, r.decided, r.shape_since_ns, r.decided_ns, r.faults
glove.stop()
```

The lock is only held to swap in a finished reading, never while the ADC is
read, so `latest()` returns at once even if the I2C bus hangs.

## The IMU (MPU-6500)

An MPU-6500 breakout (accel + gyro) on the same I2C bus as the ADS1115, at
address 0x68. `i2cdetect -y 1` should list `68` next to `40` and `48`.

| MPU-6500 pin | Goes to |
|---|---|
| VCC | Pi 3.3 V |
| GND | Pi GND |
| SCL | GPIO3 (SCL), shared with the ADS1115 |
| SDA | GPIO2 (SDA), shared with the ADS1115 |
| the rest (AD0, INT, NCS, FSYNC, ...) | not connected |

Leaving the rest unconnected relies on the board's own resistors: AD0 pulled
low (address 0x68; AD0 high would make it 0x69, `MPU6500(address=0x69)`) and
NCS pulled high (I2C, not SPI). If `68` doesn't show up, check those two.

**Orientation.** Pin row facing the wrist, chip side up (away from the hand),
the arrow on the board pointing to the fingers. Then +z points away from the
hand. To check it: hand flat, palm down and still, z reads about +1 g; point
the fingers at the floor and the arrow's axis reads about −1 g.

**Setup** (once, in `MPU6500()`): write PWR_MGMT_1 = 0x01, wait 100 ms, then
WHO_AM_I (0x75) must be 0x70 (MPU-6500), 0x71 (MPU-9250) or 0x73 (MPU-9255),
otherwise it stops with an error. Then:

| Register | Value | Meaning |
|---|---|---|
| PWR_MGMT_1 (0x6B) | 0x01 | awake, clocked by the gyro's PLL |
| CONFIG (0x1A) | 0x03 | gyro low-pass filter 41 Hz (5.9 ms delay), internal rate 1 kHz |
| ACCEL_CONFIG2 (0x1D) | 0x03 | accel low-pass filter 44.8 Hz (4.88 ms delay). On this chip CONFIG doesn't filter the accel, and the reset value leaves it at 218 Hz |
| SMPLRT_DIV (0x19) | 4 | 1 kHz / (1 + 4) = 200 Hz |
| ACCEL_CONFIG (0x1C) | 0x10 | ±8 g: 4096 counts per g |
| GYRO_CONFIG (0x1B) | 0x18 | ±2000 deg/s: 16.4 counts per deg/s |

The ranges were ±4 g and ±500 deg/s at first, but arm pumps clipped at −4 g
(accel y) and wrist twists at −500 deg/s, so both are now at their widest.
Logs recorded before the change (`imu_pump_*.csv`) still clip there.

The values were checked against the MPU-9250 Register Map (RM-MPU-9250A-00
rev 1.6) and Product Specification (PS-MPU-9250A-01 rev 1.0), which describe
the same accel/gyro chip.

**Reading.** One 14-byte burst read from 0x3B: accel x, y, z, temperature,
gyro x, y, z, each a signed 16-bit number, high byte first. One burst keeps
all seven from the same sample. Temperature is count / 333.87 + 21 °C (not
the MPU-6050's count / 340 + 36.53); it is the chip's own, a few degrees
above the room. The chip only updates 200 times a
second, so `imu_live.py` reads every 5 ms: reading faster would repeat samples.

    python tools/imu_live.py                         # on the Pi; Ctrl+C to stop
    python tools/imu_live.py --dry-run               # the fake IMU, lying still
    python tools/imu_live.py --dry-run --pump        # ... pumping on z, 2 Hz, ±1 g (--pump x: on x)
    python tools/imu_live.py --seconds 10 --log imu.csv

A new line 5 times a second (from the dry run with `--pump`): accel, gyro,
|accel| (1.000 g when still, whichever way up) and the measured sample rate.

    accel -0.004 +0.001 +1.472 g | gyro   +0.19   +0.12   -0.22 deg/s | |a| 1.472 g | 200 Hz
    accel +0.002 +0.003 +0.099 g | gyro   +0.19   -0.09   -0.00 deg/s | |a| 0.099 g | 200 Hz

At the end it prints how many reads repeated the one before (all six axes
identical: the chip had no new sample yet). A few are normal, since the Pi's
clock and the chip's differ slightly; many mean the reads are too fast.

The log (`--log`) has one row per sample: `t_ns` (`time.monotonic_ns()` just
after the read; the chip took the sample up to 5 ms earlier, and its filters
delay it by a further 5.9 ms for the gyro and 4.88 ms for the accel), `ax_g`,
`ay_g`, `az_g`, `gx_dps`, `gy_dps`, `gz_dps`, `temp_c`.

## Arm pumps (pump.py)

`PumpCounter.update(t_s, ay_g)` takes every IMU sample. Each pump is a dip in
accel y: s = −ay rises above 1.5 g and falls back below 0.9 g, and the dip's
time is its deepest point, so it is reported when it ends. A dip more than 1 s
after the last one starts a round. Dip 2 must come 0.25–0.9 s after dip 1, and
dip 3 within ±35% of that gap. If dip 3 misses but is still 0.25–0.9 s after
dip 2, dip 1 was a stray (the arm resetting before a round), so dips 2 and 3
become dips 1 and 2. Otherwise the round restarts at the newest dip. Dip 3
predicts SHOOT at t3 + (t3 − t1) / 2. Nothing waits for a 4th dip, because
many people twist the wrist on SHOOT instead. All thresholds are named at the
top of the file.

**Lift first** (`main.py --count-start lift`, the default, with `--start fist` or
`duel`). People lift the arm after the fist and only then pump down, but a small
dip before the lift (a wobble as the fist closes) used to count as beat 1. Now,
after `ImuBeats.restart()` (the fist), the counter is DISARMED: a dip is a
`("reject", t, "before lift")` event (the game logs `dip ignored`) until the arm
has been lifted: s below `LIFT_G` (−0.15 g) for `LIFT_MIN_S` (10 ms, 3 samples),
the top of the upward swing. The first dip after that is beat 1; beats 2 and 3 are
as before. With no lift within `listen_timeout_ms` (2 s) of the fist, it counts
every dip, as before. From the pump logs: before 55 of 56 real first pumps, s was
below −0.15 g for 5–51 samples in a row (median 26); before each of the 24 stray
dips that started no round, for at most 1 (`pump.py` has the numbers).
`--count-start immediate`: the first dip at all, the old way.

    python tools/pump_eval.py data/imu/imu_pump_normal.csv data/imu/imu_pump_fast.csv \
        data/imu/imu_pump_slow.csv data/imu/imu_pump_p02.csv [--plot]

To score the prediction, the real SHOOT is the 4th dip, or, if there is no 4th
dip, the gyro magnitude's peak 0.25–0.9 s after dip 3. The error is reported
for each reference apart. The error against the 4th dip is the main number.
For rounds that have both, the eval also prints how far the gyro peak is from
the 4th dip. `--plot` saves `results/pump_<log>.png`. On the first logs (p01
normal / fast / slow, and p02):

| Log | Rounds (4 dips + 3 dips) | Beat | Error vs 4th dip: mean, worst | Error vs gyro peak: mean, worst | Gyro peak − 4th dip: median (range) |
|---|---|---|---|---|---|
| normal | 13 (12 + 1) | 529 ± 24 ms | +21, +57 ms (12) | +115, +115 ms (1) | −88 ms (−140 to −50) |
| fast | 13 (12 + 1) | 347 ± 30 ms | −2, −45 ms (12) | none | −30 ms (−50 to +500) |
| slow | 12 (11 + 1) | 564 ± 70 ms | +25, −88 ms (11) | +85, +85 ms (1) | −60 ms (−90 to −35) |
| p02 | 10 (5 + 5) | 535 ± 38 ms | +5, −47 ms (5) | +68, +105 ms (5) | −50 ms (−85 to −30) |

Error = predicted − real (positive = predicted late); the number of rounds is in
brackets. Against a 4th dip, the mean error is within ±25 ms in every log, and
the worst is 88 ms, in the slow log, whose beat varies most. The gyro peak
usually comes 25–140 ms before the 4th dip, so errors against it read late.
In two fast rounds it came after the dip instead (+390 and +500 ms). The fast
log's 3-dip round is its last, and the log ends before that round's gyro
window does, so it isn't scored. Dips are reported 63–122 ms after their
deepest point on average, and the prediction comes at least 230 ms before the
real SHOOT.

## Measure on the Pi

Once the glove is wired, measure and note down:

1. **The real sample rate per finger**: the Hz figure in the live view's lines
   (`python tools/glove_live.py live --pid p01`), or from a `--log` file
   (the gaps between `t_ns`). Compare it with the ~190 Hz estimate above.
2. **The CPU % of the sampler thread**: while the live view runs, in another
   terminal: `top -H -p $(pgrep -f glove_live.py)`. `-H` lists each thread; the
   live view's main thread mostly sleeps, so the busy one is the sampler.
3. **Whether the camera's fps drops while the glove thread runs**: run
   `python vision/capture.py` (from `pi/`) alone and note its "Delivered fps",
   then again while `glove_live.py live` runs in another terminal. (Two
   processes show CPU and bus contention; once the glove runs inside
   `main.py`, check again there, since its threads will share one Python.)
4. **If the rate is too low**: the I2C bus can run at 400 kHz instead of
   100 kHz. Add `dtparam=i2c_arm_baudrate=400000` to `/boot/firmware/config.txt`
   and reboot (the ADS1115 and the PCA9685 both support 400 kHz). Then measure
   1–3 again.
5. **The IMU and the glove together**: each IMU read is ~1.6 ms on a 100 kHz
   bus, so 200 Hz takes about a third of the bus. Run `tools/imu_live.py` and
   `tools/glove_live.py live` at once and compare both rates with each alone
   (the IMU should stay at 200 Hz).

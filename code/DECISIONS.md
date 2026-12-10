# Decisions

Design decision log. Copy the template below for each new decision.

---

## Decision 1: Bela vs Pi

Options: Bela only, Bela + Pi hybrid, Pi 5 only.

Reasons for Pi-only:
one computer, codebase and power supply, so fewer failure points on demo day;
the camera and model need the Pi’s CPU anyway;
it’s easier to justify under Resourcefulness than two computers.
Trade-offs:
Linux timing jitter of a few ms, which you’ll measure;
thinner staff support, since Bela is the supported platform;
servo PWM done on the Pi.

Evidence: the handbook allows other embedded platforms (“your choice of platform will not affect your grade”). Add your fps and latency measurements once you have them.

---

## Decision 2: PS3 Eye camera settings on the Pi

### Context

PS3 Eye settings tested on the Raspberry Pi 5.

### Options considered

- Requesting 187 fps vs 125 fps at 320x240.

### Evidence

- Device `/dev/video0`, 320x240, YUYV.
- Requesting 187 fps measured ~147 fps; requesting 125 fps measured ~98 fps.

### Decision

- Format: `/dev/video0`, 320x240, YUYV.
- Manual exposure: `auto_exposure=1`, `gain_automatic=0`, `exposure=30`,
  `gain=20`, `power_line_frequency=1` (50 Hz).
- Apply these with `v4l2-ctl` AFTER OpenCV opens the camera, as opening it can
  reset them.
- Next bottleneck to measure is model inference fps, not the camera.

### Date

2026-11-05

---

## Decision 3: Game loop with swappable fake and real parts

### Context

The game loop (`pi/main.py`) had to run on a laptop before the vision model and
the servo hand exist. The hand is built by my partner, the model by me, and the
audio trigger (`cadence.py`) is done.

### Options considered

- One script calling the camera, model and servos directly.
- An abstract interface for each part (`Vision`, `Hand`), each with a Fake and a
  Real version, chosen with a flag (`--vision`, `--hand`, `--audio`).

### Evidence

- The whole game runs on the laptop with fake vision and a fake hand: a real-time
  replay of `voice_20261111-190512.wav` plays all 6 rounds.
- 74 tests run in ~3 s with no mic, camera or hand, because every part takes its
  time from a clock object and the tests use a pretend clock (`SimClock`).
- `FileAudio` gives exactly the events `cadence.py --file` gives, at the times
  they would arrive live (a test checks this).

### Decision

- Interfaces with Fake and Real versions. The real classes are stubs that say
  what to implement, and `main.py` imports one only when its flag asks, so a swap
  is one file plus one flag.
- **Contract tests** (`tests/test_vision_contract.py`, `tests/test_hand_contract.py`)
  that any implementation must pass: the fakes pass them now, and the real parts
  run the same tests (`RPS_REAL_HAND=1` / `RPS_REAL_VISION=1`).
- **Hand commands don't wait, and the last one wins.** A servo is given a target
  and travels there by itself, and the game must keep listening during a throw
  (SHOOT, a wrong word or Ctrl+C can arrive mid-move). `safe_stop()` is the
  exception: it waits until the hand is still and never raises. `run()` calls it
  whatever happens, and ignores a second Ctrl+C while it runs.
- Every game setting lives in `pi/config.py`; audio thresholds stay in
  `cadence.py` and servo angles in `real_hand.py`.

### Date

2026-11-11

---

## Decision 4: When to commit to a move – read the throw as it forms

### Context

From beat 3 the game knows when SHOOT should come (`pred`, the vowel of "shoot").
On the laptop clips beat 3 arrives ~0.5 s before `pred`, and SHOOT is confirmed
0–70 ms after it. The first design read vision once at `pred` − 300 ms and timed
the throw to land at `pred`. But at that moment the human is still pumping a
fist: vision sees "rock", so the hand would almost always play paper.

### Options considered

- **Fixed offset**: read vision once at `pred` − 300 ms (`FixedOffsetPolicy`).
- **Hold**: from beat 3, read vision every frame and commit as soon as the
  throw is readable and steady; commit at a deadline otherwise (`HoldPolicy`).
- Wait for the SHOOT confirmation, then read once: simpler, but it throws away
  throws that are readable earlier, and a fist at that moment is still ambiguous.

### Evidence

The same clip and scripted human (who forms the throw 30–40 ms after the vowel),
with the fake hand (moves of 0.20–0.30 s):

| Policy | Readable rounds won | Hand lands after the vowel |
|---|---|---|
| fixed (−300 ms) | 1 of 4 (2 draws, 1 loss): it saw "rock" in every round | +15 to +81 ms |
| hold | 4 of 4 | +275 to +569 ms |

The other 2 rounds (stale camera, low confidence) took the random fallback in both runs.

The fist is the hard case: every throw starts as a fist, so a fist still
closed just after SHOOT may be a slow paper. With rock counted after 3 frames,
a paper formed 90 ms after SHOOT was misread as rock.

### Decision

- `HoldPolicy` is the default. It commits on paper or scissors seen on every
  frame for `hold_ms` (25 ms). A fist only counts as rock on frames captured
  after SHOOT is confirmed, and needs `rock_hold_ms` (100 ms).
  Otherwise it commits at `pred` + `deadline_ms` (200) on the latest reading, or
  a random fallback if that reading is stale, unsure or "none".
- The holds are set in ms, not frames (changed 2026-11-12). The policy turns
  them into frames at the frame rate it measures each round, so they keep their
  meaning when the rate changes: the camera gives ~147 fps (Decision 2), the
  fake 120, and the model may well be slower. 25 ms is 3 frames at 120 fps and
  4 at 147. The log records the rate (`vision_fps`).
- The hand never lands before `pred` (an early commit waits), so it can't show
  its move before the human throws.
- `FixedOffsetPolicy` stays (`--policy fixed`) for comparison.
- Cost: the hand lands ~0.3–0.6 s after the human with the fake move times, so
  a fast `throw()` matters most. The thresholds are placeholders until
  `gesture_onset` (tools/README.md) measures when gestures become readable in
  the training clips.

### Date

2026-11-11

---

## Decision N: <title>

### Context

### Options considered

### Evidence

### Decision

### Date

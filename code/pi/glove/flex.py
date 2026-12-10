"""The glove's logic: flex sensor volts -> bend -> bent/straight -> shape.

Each finger's flex sensor sits in a voltage divider read by the ADS1115
(ads1115.py) or, in a dry run, by FakeGlove (fake_glove.py). Then, every sample:

1. Volts -> bend. Every hand (and every fit of the glove) gives different volts,
   so each person is calibrated: their open hand and their fist are recorded.
   bend = 0.0 at the open-hand volts, 1.0 at the fist volts, proportional in
   between and clamped to 0..1. It works whichever way the voltage moves (on
   this glove it falls as the finger bends).
2. Bend -> "bent" or "straight" (Finger), with hysteresis: a finger becomes bent
   above glove_bent_above (0.6) and straight again only below
   glove_straight_below (0.4), so a finger held near the line doesn't flicker.
3. Fingers -> shape (SHAPES): both straight = paper, index straight and ring
   bent = scissors, both bent = rock, index bent and ring straight = unknown.
4. How sure: a confidence (0..1) and a score per gesture (summing to 1), so the
   glove can later be combined with the camera's probabilities.
5. Steady: a shape is "decided" once it has held for glove_hold_ms
   (glove_rock_hold_ms for rock), like the game's HoldPolicy (control/decision.py).
   It only counts as held while the confidence is at least glove_min_conf: a
   finger near the middle is on its way somewhere, so the hold restarts, and a
   decided shape goes back to undecided until it has held again.

Faults: a reading below glove_fault_low_v (0.3 V) or above glove_fault_high_v
(3.1 V) means that finger's wiring is broken. A faulty finger is never
classified: the shape is "fault", the confidence 0 and every score 1/3.

Glove does all this in a background thread, sample after sample; latest()
returns the newest GloveReading at once (it never waits for the ADC).
The settings are in config.py; calibrations in data/glove_calib/<pid>.json.
"""

import dataclasses
import json
import re
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config import CONFIG, GESTURES

CHANNELS = {"index": 0, "ring": 1}  # finger -> ADS1115 input (A0, A1)
FINGERS = tuple(CHANNELS)
CALIB_DIR = Path(__file__).resolve().parents[2] / "data" / "glove_calib"

# (index, ring) -> shape
SHAPES = {("straight", "straight"): "paper",
          ("straight", "bent"): "scissors",
          ("bent", "bent"): "rock",
          ("bent", "straight"): "unknown"}
NO_INFORMATION = {g: 1 / 3 for g in GESTURES}  # the scores when the glove can't tell
RATE_WINDOW_NS = 1_000_000_000  # rate_hz counts the samples of the last second
I2C_ERROR_PAUSE_S = 0.01        # after an I2C error, wait this long before trying again


# --- Faults ----------------------------------------------------------------------

def fault_in(volts, config=CONFIG):
    """Why this reading means broken wiring, or "" if it looks fine."""
    if volts < config.glove_fault_low_v:
        return f"{volts:.2f} V < {config.glove_fault_low_v} V: sensor disconnected?"
    if volts > config.glove_fault_high_v:
        return f"{volts:.2f} V > {config.glove_fault_high_v} V: 47k resistor missing?"
    return ""


# --- Calibration -------------------------------------------------------------------

@dataclass(frozen=True)
class Calibration:
    """One person's volts per finger with the hand open and in a fist, and (from
    tools/calibrate_palm.py) the glove IMU's accel vector, in g, palm down and up."""
    pid: str
    open_v: dict  # {finger: volts}
    fist_v: dict  # {finger: volts}
    palm_down: tuple | None = None  # (x, y, z)
    palm_up: tuple | None = None

    def bend(self, finger, volts):
        """0.0 = as in the open hand .. 1.0 = as in the fist, clamped to 0..1."""
        b = (volts - self.open_v[finger]) / (self.fist_v[finger] - self.open_v[finger])
        return max(0.0, min(1.0, b))


def make_calibration(pid, open_v, fist_v, config=CONFIG):
    """A Calibration from measured volts ({finger: volts} each). Raises ValueError
    if a finger barely changed between open and fist."""
    for finger in FINGERS:
        span = abs(fist_v[finger] - open_v[finger])
        if span < config.glove_min_span_v:
            raise ValueError(f"{finger}: open {open_v[finger]:.3f} V and fist "
                             f"{fist_v[finger]:.3f} V are only {span * 1000:.0f} mV apart "
                             f"(need {config.glove_min_span_v} V): check the sensor and "
                             f"its wiring, and try again")
    return Calibration(pid, dict(open_v), dict(fist_v))


def measure(source, seconds, config=CONFIG, now_ns=time.monotonic_ns):
    """Read both fingers again and again for `seconds`. Returns ({finger: median
    volts}, {finger: max - min volts}). Raises ValueError on a faulty reading."""
    samples = {finger: [] for finger in FINGERS}
    end = now_ns() + int(seconds * 1e9)
    while now_ns() < end or not samples[FINGERS[0]]:
        for finger, channel in CHANNELS.items():
            volts = source.read_volts(channel)
            problem = fault_in(volts, config)
            if problem:
                raise ValueError(f"{finger}: {problem}")
            samples[finger].append(volts)
    medians = {finger: statistics.median(v) for finger, v in samples.items()}
    spreads = {finger: max(v) - min(v) for finger, v in samples.items()}
    return medians, spreads


def calibration_path(pid, folder=CALIB_DIR):
    if not re.fullmatch(r"[a-z]\d+", pid or ""):
        raise ValueError(f"participant ID must look like p01 or g01, not {pid!r}")
    return Path(folder) / f"{pid}.json"


def _update_file(pid, entries, folder):
    """Write entries into data/glove_calib/<pid>.json, keeping what else it holds."""
    path = calibration_path(pid, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update({"pid": pid, "saved": datetime.now().isoformat(timespec="seconds"), **entries})
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def save_calibration(cal, folder=CALIB_DIR):
    """Write the fingers to data/glove_calib/<pid>.json (a palm calibration already
    there is kept). Returns its path."""
    return _update_file(cal.pid, {finger: {"channel": CHANNELS[finger],
                                           "open_v": round(cal.open_v[finger], 5),
                                           "fist_v": round(cal.fist_v[finger], 5)}
                                  for finger in FINGERS}, folder)


def save_palm(pid, palm_down, palm_up, folder=CALIB_DIR):
    """Write the palm-down and palm-up accel vectors (tools/calibrate_palm.py) to
    data/glove_calib/<pid>.json, keeping the fingers. Returns its path."""
    return _update_file(pid, {"palm_down": [round(a, 4) for a in palm_down],
                              "palm_up": [round(a, 4) for a in palm_up]}, folder)


def load_calibration(pid, folder=CALIB_DIR, config=CONFIG):
    path = calibration_path(pid, folder)
    if not path.exists():
        raise FileNotFoundError(f"no calibration for {pid} ({path}). Make one with:  "
                                f"python tools/glove_live.py calibrate --pid {pid}")
    data = json.loads(path.read_text())
    if not all(f in data for f in FINGERS):
        raise ValueError(f"{path} has no finger calibration. Make one with:  "
                         f"python tools/glove_live.py calibrate --pid {pid}")
    cal = make_calibration(pid, {f: data[f]["open_v"] for f in FINGERS},
                           {f: data[f]["fist_v"] for f in FINGERS}, config)
    palm = {k: tuple(data[k]) for k in ("palm_down", "palm_up") if k in data}
    return dataclasses.replace(cal, **palm)


# --- One finger, and how sure ----------------------------------------------------------

def midpoint(config):
    """Halfway between the two thresholds: 0.5 with the defaults."""
    return (config.glove_bent_above + config.glove_straight_below) / 2


class Finger:
    """One finger's state, "bent" or "straight", with hysteresis."""

    def __init__(self, config=CONFIG):
        self.cfg = config
        self.state = None  # None before the first reading, and after a fault

    def update(self, bend):
        """Feed one bend (None for a faulty reading). Returns the state."""
        if bend is None:          # faulty: start afresh once it works again
            self.state = None
        elif self.state is None:  # the first reading: whichever side of the middle it's on
            self.state = "bent" if bend >= midpoint(self.cfg) else "straight"
        elif bend > self.cfg.glove_bent_above:
            self.state = "bent"
        elif bend < self.cfg.glove_straight_below:
            self.state = "straight"
        # (between the two thresholds the state stays as it was)
        return self.state


def p_bent(bend, config=CONFIG):
    """How likely this finger is bent, 0..1: 0 fully open, 0.5 at the midpoint,
    1 fully closed. (With the default thresholds, it is the bend itself.)"""
    mid = midpoint(config)
    if bend >= mid:
        return 0.5 + 0.5 * (bend - mid) / (1 - mid)
    return 0.5 - 0.5 * (mid - bend) / mid


def scores_of(p_index, p_ring):
    """{gesture: score}, summing to 1, from how likely each finger is bent.

    The two fingers are treated as independent: rock = both bent, paper = both
    straight, scissors = index straight and ring bent. The fourth combination,
    index bent and ring straight, is not a throw: its share says nothing about
    which gesture it is, so it is split equally between the three.
    """
    unknown = p_index * (1 - p_ring)
    return {"rock": p_index * p_ring + unknown / 3,
            "paper": (1 - p_index) * (1 - p_ring) + unknown / 3,
            "scissors": (1 - p_index) * p_ring + unknown / 3}


# --- The whole glove ------------------------------------------------------------------

@dataclass(frozen=True)
class GloveReading:
    """One sample, and what it means. Times are time.monotonic_ns()."""
    t_ns: int              # when the sample was complete (A0 is read ~1.5 ms before A1)
    volts: dict            # {finger: volts} (None after an I2C error)
    faults: dict           # {finger: why it looks broken, or ""}
    bends: dict            # {finger: 0.0 open .. 1.0 fist} (None if faulty)
    fingers: dict          # {finger: "bent" or "straight"} (None if faulty)
    shape: str             # rock, paper, scissors, unknown or fault
    confidence: float      # 0..1: how clearly the less clear finger is bent or straight
    scores: dict           # {gesture: 0..1}, summing to 1
    shape_since_ns: int    # the first sample of this shape (since it last changed)
    held_since_ns: int | None  # the first sample of the current hold: this shape with
                               # confidence >= glove_min_conf (None while it isn't held)
    decided_ns: int | None  # the sample at which it had held long enough (None until then)
    rate_hz: float | None  # samples per second (of each finger), over the last second

    @property
    def decided(self):
        """Has the shape held for its hold time? (Only rock, paper and scissors can.)"""
        return self.decided_ns is not None


class Glove:
    """Turns samples into GloveReadings; start() does it in a background thread.

    source: anything with read_volts(channel): an ADS1115 or a FakeGlove.
    on_sample: called with every GloveReading, in the sampler thread (for a log).
    """

    def __init__(self, source, calibration, config=CONFIG, now_ns=time.monotonic_ns,
                 on_sample=None):
        self.source, self.cal, self.cfg = source, calibration, config
        self.now_ns, self.on_sample = now_ns, on_sample
        self._fingers = {finger: Finger(config) for finger in FINGERS}
        self._shape = self._since_ns = None  # the hold-time tracking
        self._held_since_ns = self._decided_ns = None
        self._times = deque()  # the t_ns of the last second's samples (for rate_hz)
        self._latest = None
        self._lock = threading.Lock()  # guards _latest, shared with latest()
        self._stop = threading.Event()
        self._thread = None

    # --- Reading -------------------------------------------------------------------

    def latest(self):
        """The newest GloveReading (None before the first sample). Never waits for the
        ADC: the lock is only ever held to swap in a finished reading."""
        with self._lock:
            return self._latest

    def step(self):
        """Read both fingers (A0, then A1) and classify them. Returns the reading."""
        try:
            volts = {finger: self.source.read_volts(channel)
                     for finger, channel in CHANNELS.items()}
            error = ""
        except OSError as e:  # an I2C error: report it as a fault, keep going
            volts, error = {finger: None for finger in FINGERS}, f"i2c error: {e}"
            time.sleep(I2C_ERROR_PAUSE_S)
        return self.update(volts, self.now_ns(), error)

    def update(self, volts, t_ns, error=""):
        """Classify one sample, {finger: volts} taken at t_ns, and make it the latest.
        (step() calls this; the tests call it straight with made-up volts.)"""
        faults, bends, states = {}, {}, {}
        for finger in FINGERS:
            faults[finger] = error or fault_in(volts[finger], self.cfg)
            bends[finger] = None if faults[finger] else self.cal.bend(finger, volts[finger])
            states[finger] = self._fingers[finger].update(bends[finger])

        if any(faults.values()):  # never classify on a faulty finger
            shape, confidence, scores = "fault", 0.0, dict(NO_INFORMATION)
        else:
            shape = SHAPES[states["index"], states["ring"]]
            p = {finger: p_bent(bends[finger], self.cfg) for finger in FINGERS}
            # 0 at the midpoint, 1 fully open or closed; the less clear finger counts
            confidence = min(abs(2 * p[finger] - 1) for finger in FINGERS)
            scores = scores_of(p["index"], p["ring"])

        self._hold(shape, confidence, t_ns)
        reading = GloveReading(t_ns, dict(volts), faults, bends, states, shape, confidence,
                               scores, self._since_ns, self._held_since_ns, self._decided_ns,
                               self._rate(t_ns))
        with self._lock:
            self._latest = reading
        if self.on_sample:
            self.on_sample(reading)
        return reading

    def _hold(self, shape, confidence, t_ns):
        """Like HoldPolicy: decided once the same shape has been seen, with confidence
        >= glove_min_conf, on every sample for the hold time."""
        if shape != self._shape:  # a new shape
            self._shape, self._since_ns = shape, t_ns
            self._held_since_ns = self._decided_ns = None
        if shape not in GESTURES or confidence < self.cfg.glove_min_conf:
            self._held_since_ns = self._decided_ns = None  # not held: start counting again
            return
        if self._held_since_ns is None:
            self._held_since_ns = t_ns
        hold_ms = self.cfg.glove_rock_hold_ms if shape == "rock" else self.cfg.glove_hold_ms
        if self._decided_ns is None and t_ns - self._held_since_ns >= hold_ms * 1_000_000:
            self._decided_ns = t_ns

    def _rate(self, t_ns):
        """Samples per second over the last second (None until there are two)."""
        self._times.append(t_ns)
        while t_ns - self._times[0] > RATE_WINDOW_NS:
            self._times.popleft()
        if t_ns <= self._times[0]:
            return None
        return (len(self._times) - 1) * 1e9 / (t_ns - self._times[0])

    # --- The background thread ------------------------------------------------------

    def start(self):
        """Sample continuously in a background thread until stop()."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="glove", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self):
        while not self._stop.is_set():
            self.step()

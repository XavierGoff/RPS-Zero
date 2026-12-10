"""ServoHand: the hand's servos on the PCA9685 (pca9685.py).

Positions are fractions: 0 = open, 1 = closed. calibration.json turns them into
pulse widths, per servo (tune it with tools/servo_jog.py). A position can also be
the name of an extra pulse width in calibration.json: "palm_up" is the wrist's
palm_up_us, beyond its closed end (RealHand.beckon()). For the wrist and the
elbow, open and closed are just the two ends of their travel: WRIST_POSES below
says where the wrist goes in each pose, real_hand.py which end of the elbow is
"up". The game doesn't use this class directly; RealHand (real_hand.py) turns
each game command into one ServoHand command.

The last command wins. Each command takes a new number from a counter, and a
write still waiting from an older command (a staggered finger, the pump's
up-stroke from after()) is dropped if a newer command has come in by then.
One lock guards the counter and the I2C bus.

stagger_ms > 0 spaces out the servos of one command to spread the current spikes.
The writes then run in a background thread, so a command still returns at once,
but the last servo starts (number of servos - 1) * stagger_ms late.

Try it (on a real board the hand WILL move):
    python pi/control/servo_hand.py --dry-run [--stagger-ms 10]
"""

import json
import threading
import time
from pathlib import Path

CALIBRATION = Path(__file__).resolve().parent / "calibration.json"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SERVOS = FINGERS + ("wrist", "elbow")

# How closed each finger is in each pose: 0 = open, 1 = closed.
POSES = {
    "open":     {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
    "rock":     {"thumb": 1.0, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
    "paper":    {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
    "scissors": {"thumb": 1.0, "index": 0.0, "middle": 0.0, "ring": 1.0, "pinky": 1.0},
    # Slightly curled: nothing pushing against an end stop. (relax() is different:
    # it cuts the PWM.)
    "relax":    {"thumb": 0.2, "index": 0.2, "middle": 0.2, "ring": 0.2, "pinky": 0.2},
}

# Where the wrist goes in each pose, sent in the same command as the fingers.
WRIST_OPEN, WRIST_CLOSED = 0.0, 1.0  # = the wrist's open_us / closed_us in calibration.json
WRIST_POSES = {
    "open":     WRIST_CLOSED,
    "rock":     WRIST_CLOSED,
    "paper":    WRIST_OPEN,
    "scissors": WRIST_CLOSED,
    "relax":    WRIST_CLOSED,
}


def pose_targets(name):
    """Everything a pose moves, in the order it is sent: the wrist, then the fingers."""
    if name not in POSES:
        raise ValueError(f"not a pose: {name!r} (expected one of {tuple(POSES)})")
    return {"wrist": WRIST_POSES[name], **POSES[name]}


def load_calibration(path=CALIBRATION):
    """{servo: {"channel", "open_us", "closed_us"}} from calibration.json."""
    cal = json.loads(Path(path).read_text())
    for name in SERVOS:
        missing = {"channel", "open_us", "closed_us"} - set(cal.get(name, {}))
        if missing:
            raise ValueError(f"{path}: {name!r} needs {sorted(missing)}")
    return cal


def save_calibration(cal, path=CALIBRATION):
    """Write calibration.json back, one line per servo."""
    lines = [f"  {json.dumps(name)}: {json.dumps(entry)}" for name, entry in cal.items()]
    Path(path).write_text("{\n" + ",\n".join(lines) + "\n}\n")


class ServoHand:
    """The servos, by name. Every command returns within a few ms."""

    def __init__(self, calibration=CALIBRATION, stagger_ms=0, dry_run=False, say=None,
                 driver=None):
        """calibration: a path or a dict like calibration.json. driver: a PCA9685,
        or anything with set_pulse_us() and all_off() (the tests pass their own)."""
        self.say = say or (lambda message: print(f"[servos] {message}"))
        self.cal = calibration if isinstance(calibration, dict) else load_calibration(calibration)
        self.stagger_ms = stagger_ms
        if driver is None:
            from control.pca9685 import PCA9685
            driver = PCA9685(dry_run=dry_run, say=self.say)
        self.driver = driver
        self.pulses = {}            # the last pulse sent to each servo, in us
        self._lock = threading.Lock()
        self._command = 0           # the "last command wins" counter

    # --- Commands -----------------------------------------------------------------

    def set_finger(self, name, fraction):
        """One finger: 0 = open .. 1 = closed."""
        if name not in FINGERS:
            raise ValueError(f"not a finger: {name!r} (expected one of {FINGERS})")
        self.move({name: fraction})

    def set_servo(self, name, fraction):
        """Any servo, the wrist and elbow included: 0 = its open_us .. 1 = its closed_us."""
        self.move({name: fraction})

    def set_pulse(self, name, us):
        """Any servo, straight in microseconds (for calibrating). Returns the pulse
        sent (clamped to 500-2500 us)."""
        self._check(name)
        with self._lock:
            self._command += 1
            return self._send(name, us)

    def pose(self, name):
        """rock, paper, scissors, open or relax: the fingers and the wrist, in one
        command (not the elbow), and log how long it took."""
        self.move(pose_targets(name), label=f"pose {name}")

    def move(self, targets, label=None):
        """One command: {servo: fraction or position name}, sent in that order. With a
        label, log how long it took."""
        for name, value in targets.items():
            self._check(name, value)  # before anything moves
        with self._lock:
            self._command += 1
            command = self._command
        if self.stagger_ms > 0 and len(targets) > 1:
            threading.Thread(target=self._write, args=(dict(targets), command, label),
                             daemon=True).start()
        else:
            self._write(targets, command, label)

    def after(self, delay_s, targets, label=None):
        """The second half of the current command: move targets delay_s from now,
        unless a newer command has come in by then (e.g. the pump's up-stroke)."""
        for name, value in targets.items():
            self._check(name, value)
        with self._lock:
            command = self._command
        timer = threading.Timer(delay_s, self._write, args=(dict(targets), command, label))
        timer.daemon = True
        timer.start()

    def relax(self):
        """Cut the PWM to every servo: they go limp. Cancels anything still pending."""
        with self._lock:
            self._command += 1
            self.driver.all_off()

    # --- Inside -----------------------------------------------------------------------

    def _write(self, targets, command, label):
        """Send targets in order, stagger_ms apart. Stop if a newer command comes in."""
        start = time.perf_counter()  # (monotonic() only ticks every ~15 ms on Windows)
        for i, (name, fraction) in enumerate(targets.items()):
            if i and self.stagger_ms > 0:
                time.sleep(self.stagger_ms / 1000)
            with self._lock:
                if command != self._command:
                    if label:
                        self.say(f"{label}: cut off by a newer command after "
                                 f"{i} of {len(targets)} servos")
                    return
                self._send(name, self._us(name, fraction))
        if label:
            ms = (time.perf_counter() - start) * 1000
            staggered = f" (staggered {self.stagger_ms:g} ms apart)" if self.stagger_ms > 0 else ""
            self.say(f"{label}: {len(targets)} servos in {ms:.1f} ms{staggered}")

    def _send(self, name, us):
        """Write one pulse. Call with the lock held."""
        self.pulses[name] = self.driver.set_pulse_us(self.cal[name]["channel"], us)
        return self.pulses[name]

    def _us(self, name, fraction):
        """The pulse width for a fraction (clamped to 0..1) of this servo's travel, or
        for a named position (e.g. "palm_up": the servo's palm_up_us)."""
        c = self.cal[name]
        if isinstance(fraction, str):
            return c[f"{fraction}_us"]
        fraction = max(0.0, min(1.0, fraction))
        return c["open_us"] + fraction * (c["closed_us"] - c["open_us"])

    def _check(self, name, value=0.0):
        if name not in self.cal:
            raise ValueError(f"not a servo: {name!r} (expected one of {tuple(self.cal)})")
        if isinstance(value, str) and f"{value}_us" not in self.cal[name]:
            raise ValueError(f"{name} has no {value}_us in calibration.json")


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "control.pca9685" imports
    ap = argparse.ArgumentParser(description="Go through every pose, then relax().")
    ap.add_argument("--dry-run", action="store_true", help="print the pulses instead of sending")
    ap.add_argument("--stagger-ms", type=float, default=0, help="space out the servos (default 0)")
    args = ap.parse_args()
    hand = ServoHand(stagger_ms=args.stagger_ms, dry_run=args.dry_run)
    for pose in POSES:
        hand.pose(pose)
        time.sleep(0.8)
    hand.relax()

"""FakeVision: pretend gesture recognition, so the game runs without a camera or model.

Modes:
    random    a new random gesture (with a random confidence) every fake_random_change_s
    keyboard  r / p / s = rock / paper / scissors, n = none; the gesture stays until
              the next key (like holding your hand still)
    scripted  gestures from rows of (time_s, label, confidence), time_s counted from
              the start of the run. The label "freeze" stalls the camera: latest()
              keeps returning the last frame, which goes stale, until the next row.

Like a real camera it delivers frames at fake_fps, and each prediction is ready
fake_latency_ms after its frame was captured.
"""

import _thread
import math
import os
import random
import sys
import threading
import time

from clock import Clock
from config import CONFIG
from vision.gesture import LABELS, GesturePrediction, Vision

MODES = ("random", "keyboard", "scripted")
KEYS = {"r": "rock", "p": "paper", "s": "scissors", "n": "none"}


def load_script(path):
    """Read a scripted-mode CSV: time_s,label[,confidence] per line (# starts a comment)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line or line.startswith("time"):
                continue
            parts = [p.strip() for p in line.split(",")]
            label = parts[1]
            if label not in LABELS and label != "freeze":
                raise ValueError(f"{path} line {number}: unknown label {label!r}")
            confidence = float(parts[2]) if len(parts) > 2 and parts[2] else 0.9
            rows.append((float(parts[0]), label, confidence))
    return rows


class FakeVision(Vision):
    """Fake gesture recogniser; see the module docstring for the modes."""

    def __init__(self, mode="random", script=None, config=CONFIG, clock=None, t0=None,
                 say=None, read_keys=True):
        """t0: the run's start time (default: when start() is called). read_keys=False
        skips the keyboard thread in keyboard mode (tests call press() instead)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if mode == "scripted" and not script:
            raise ValueError("scripted mode needs a script")
        self.mode = mode
        self.script = sorted(script or [], key=lambda row: row[0])
        self.cfg = config
        self.clock = clock or Clock()
        self.t0 = t0
        self.say = say or (lambda message: print(f"[vision] {message}"))
        self.read_keys = read_keys
        self.rng = random.Random(config.seed)
        self.key_label = "none"
        self._random = None        # (time slot, label, confidence) in random mode
        self._running = False
        self._key_thread = None

    def start(self):
        if self.t0 is None:
            self.t0 = self.clock.now()
        self._running = True
        if self.mode == "keyboard" and self.read_keys:
            self._key_thread = threading.Thread(target=self._read_keys, daemon=True)
            self._key_thread.start()
            self.say("keyboard: r = rock, p = paper, s = scissors, n = none")

    def stop(self):
        self._running = False
        if self._key_thread is not None:
            self._key_thread.join(timeout=0.5)
            self._key_thread = None

    def latest(self):
        if not self._running:
            return None
        frame = self._newest_frame(self.clock.now())
        if frame is None:
            return None
        if self.mode == "keyboard":
            return GesturePrediction.from_label(self.key_label, 1.0, frame)
        if self.mode == "random":
            return self._random_at(frame)
        return self._scripted_at(frame)

    def press(self, key):
        """Handle one key press (from the keyboard thread, or a test)."""
        label = KEYS.get(key.lower())
        if label is not None:
            self.key_label = label
            self.say(f"key {key!r}: {label}")

    # ------------------------------------------------------------------ helpers
    def _newest_frame(self, now):
        """Capture time of the newest frame whose prediction is ready by now."""
        return self._frame_at_or_before(now - self.cfg.fake_latency_ms / 1000)

    def _frame_at_or_before(self, t):
        """Capture time of the last frame captured at or before t (None before the first)."""
        k = math.floor((t - self.t0) * self.cfg.fake_fps + 1e-9)
        return None if k < 0 else self.t0 + k / self.cfg.fake_fps

    def _random_at(self, frame):
        slot = int((frame - self.t0) / self.cfg.fake_random_change_s)
        if self._random is None or self._random[0] != slot:
            self._random = (slot, self.rng.choice(LABELS), round(self.rng.uniform(0.4, 1.0), 2))
        _, label, confidence = self._random
        return GesturePrediction.from_label(label, confidence, frame)

    def _scripted_at(self, frame):
        rows = [r for r in self.script if self.t0 + r[0] <= frame]
        if rows and rows[-1][1] == "freeze":
            # The camera stalled: the newest frame is the last one before the freeze.
            frame = self._frame_at_or_before(self.t0 + rows[-1][0])
            if frame is None:
                return None
        gestures = [r for r in self.script if self.t0 + r[0] <= frame and r[1] != "freeze"]
        if not gestures:
            return GesturePrediction.from_label("none", 1.0, frame)
        _, label, confidence = gestures[-1]
        return GesturePrediction.from_label(label, confidence, frame)

    def _read_keys(self):
        """Keyboard thread: one key at a time, no Enter needed."""
        if os.name == "nt":
            import msvcrt
            while self._running:
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key == "\x03":          # Ctrl+C read as a key: pass it on
                        _thread.interrupt_main()
                    else:
                        self.press(key)
                else:
                    time.sleep(0.01)
            return
        import select
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)                  # keys arrive at once; Ctrl+C still works
            while self._running:
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    self.press(sys.stdin.read(1))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

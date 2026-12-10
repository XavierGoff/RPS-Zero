"""FakeHand: prints each command with its time and pretends to move.

Each move takes the time set in config.py (fake_move_s, fake_pump_s,
fake_shoot_s, fake_pose_s), but like the real hand the commands return at once: FakeHand just
remembers where it is heading (target) and when it gets there (busy_until), so
the tests can check it is never left mid-move.
"""

import math

from clock import Clock
from config import CONFIG
from control.hand import GESTURES, Hand


class FakeHand(Hand):
    """A hand that only prints."""

    def __init__(self, config=CONFIG, clock=None, say=None):
        self.cfg = config
        self.clock = clock or Clock()
        self.say = say or (lambda message: print(f"[hand] {message}"))
        self.target = "OFF"        # the pose or gesture it is at, or heading for
        self.doing = ""            # the last command
        self.busy_until = -math.inf
        self.released = False      # safe_stop() has finished
        self.history = []          # (time, command), for the tests
        self.pumps = []            # (time, down_s) of each pump, for the tests

    def is_moving(self):
        """Still on its way to the target? (FakeHand only, for the tests.)"""
        return self.clock.now() < self.busy_until

    def _move(self, command, target, seconds):
        now = self.clock.now()
        cut = f" (cuts off {self.doing})" if self.is_moving() else ""
        self.history.append((now, command))
        self.target, self.doing, self.busy_until = target, command, now + seconds
        self.say(f"{command} -> {target}, done in {seconds * 1000:.0f} ms{cut}")

    def start(self):
        self.released = False
        self._move("start", "REST", self.cfg.fake_pose_s)

    def ready_pose(self):
        self._move("ready_pose", "READY", self.cfg.fake_pose_s)

    def pump(self, down_s=None):
        self.pumps.append((self.clock.now(), down_s))
        if down_s is not None:
            self.say(f"pump: down for {down_s * 1000:.0f} ms")
        self._move("pump", "READY", self.cfg.fake_pump_s)

    def shoot(self):
        self._move("shoot", "SHOOT", self.cfg.fake_shoot_s)

    def throw(self, gesture):
        seconds = self.estimated_move_time_s(gesture)  # ValueError if not a gesture
        self._move(f"throw({gesture})", gesture, seconds)

    def beckon(self):
        self._move("beckon", "READY", self.cfg.fake_beckon_s)

    def dismiss(self):
        self._move("dismiss", "READY", self.cfg.fake_dismiss_s)

    def reset(self):
        self._move("reset", "REST", self.cfg.fake_pose_s)

    def safe_stop(self):
        try:
            if self.target == "OFF":
                self.say("safe_stop: never started, nothing to do")
                return
            if self.released:
                self.say("safe_stop: already stopped")
                return
            if self.target != "REST" or self.is_moving():
                self._move("safe_stop", "REST", self.cfg.fake_pose_s)
                self.clock.sleep(self.busy_until - self.clock.now())  # wait until it's still
            self.released = True
            self.history.append((self.clock.now(), "release"))
            self.say("safe_stop: still at REST, servos released")
        except Exception as e:  # safe_stop must never raise
            self.say(f"safe_stop: error ignored: {e!r}")

    def estimated_move_time_s(self, gesture):
        if gesture not in GESTURES:
            raise ValueError(f"not a gesture: {gesture!r} (expected one of {GESTURES})")
        return float(self.cfg.fake_move_s[gesture])

    def estimated_shoot_time_s(self):
        return float(self.cfg.fake_shoot_s)

    def estimated_beckon_time_s(self):
        return float(self.cfg.fake_beckon_s)

    def estimated_dismiss_time_s(self):
        return float(self.cfg.fake_dismiss_s)

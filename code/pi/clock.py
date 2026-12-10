"""Clocks for the game loop.

Every part of the game asks a clock object for the time instead of calling
time.monotonic() itself. Normally that is Clock: time.monotonic(), the same
clock the camera and the audio use. The tests use SimClock instead, whose
sleep() moves time forward without waiting, so a whole round runs in
milliseconds and every time in it is exact.
"""

import time


class Clock:
    """The real clock: time.monotonic() and time.sleep()."""

    def now(self):
        return time.monotonic()

    def sleep(self, seconds):
        if seconds > 0:
            time.sleep(seconds)


class SimClock:
    """A pretend clock for tests: sleep() advances the time instantly."""

    def __init__(self, start=0.0):
        self.t = start

    def now(self):
        return self.t

    def sleep(self, seconds):
        if seconds > 0:
            self.t += seconds

    def advance_to(self, t):
        """Jump forward to t (never backwards)."""
        self.t = max(self.t, t)

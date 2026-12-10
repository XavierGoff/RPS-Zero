"""The arm pumps as the game's beats: the IMU in place of the audio chant.

ImuBeats has the same interface as audio/sources.LiveAudio (start(), stop(),
get(timeout)) and gives the same event tuples, timed with the game's clock
(time.monotonic, in seconds), so run() and Game use it unchanged:
    ("beat", t, n, None)        dips 1 and 2 (pump.PumpCounter)
    ("beat", t, 3, shoot_t)     dip 3, which predicts SHOOT at shoot_t
    ("reject", t, "before lift") count_start "lift": a dip after restart() (the fist)
                                but before the arm was lifted (pump.PumpCounter)
    ("shoot", t, detected_at)   SHOOT, at most once per round: a 4th dip, or the
                                wrist twisting (gyro magnitude above SHOOT_GYRO_DPS)
                                0.25-0.9 s after dip 3, whichever comes first
t is when the dip was deepest or the twist began. detected_at is never before
shoot_t: HoldPolicy only counts a fist as rock on frames after detected_at, and
the twist starts ~100 ms before SHOOT, while the fist is still the pump.

Main: python pi/main.py --beats imu (the MPU-6500) or --beats imu-fake.
"""

import math
import queue
import threading
import time
from collections import deque

from glove.pump import PumpCounter

SHOOT_GYRO_DPS = 300            # the wrist twist that replaces a 4th pump: gyro above this
TWIST_FROM_S = 0.25             # look for the twist from this long after dip 3...
TWIST_TO_S = 0.9                # ...until this long after it
PERIOD_NS = 5_000_000           # read every 5 ms: the IMU's 200 Hz
RATE_WINDOW_NS = 1_000_000_000  # the sample rate counts the last second's samples
I2C_ERROR_PAUSE_S = 0.01        # after an I2C error, wait this long before trying again


class ImuBeats:
    """source: anything with read() -> ImuSample and close(): an MPU6500 or a FakeMPU6500."""

    def __init__(self, source, say=print, emit=True, count_start="immediate",
                 lift_timeout_s=None):
        """emit=False: only sample (latest()), no beat events: the palm sensor for
        main.py --start duel when the beats come from elsewhere. count_start (main.py
        --count-start): after restart(), "lift": beat 1 is the first dip after the arm
        is lifted (a dip before it is a reject), or after lift_timeout_s without a
        lift the first dip, as before; "immediate": the first dip, as before."""
        if count_start not in ("lift", "immediate"):
            raise ValueError(f"count_start must be lift or immediate, not {count_start!r}")
        self.source, self.say, self.emit = source, say, emit
        self.count_start, self.lift_timeout_s = count_start, lift_timeout_s
        self._latest = None            # the newest ImuSample
        self._restart = False          # restart(): count from beat 1 at the next sample
        self.counter = PumpCounter()
        self.t3 = self.shoot_t = None  # dip 3 and the predicted SHOOT, until SHOOT is seen
        self.events = queue.Queue()
        self.errors = 0                # I2C errors so far
        self.rate_hz = None            # samples per second, over the last second
        self._times = deque()          # the t_ns of the last second's samples
        self._stop = threading.Event()
        self._thread = None

    def latest(self):
        """The newest ImuSample (None before the first). Never waits."""
        return self._latest

    def restart(self):
        """Count from beat 1 again: the next pump is beat 1 (main.py --start fist/duel,
        at the fist). Takes effect at the next sample, in the reading thread."""
        self._restart = True

    def step(self, sample):
        """One ImuSample. Returns the events it causes (a list, usually empty)."""
        self._latest = sample
        if self._restart:
            self._restart = False
            self.counter, self.t3 = PumpCounter(self.count_start == "lift",
                                                self.lift_timeout_s), None
        if not self.emit:
            return []
        now = sample.t_ns / 1e9
        events = []
        waiting = self.counter.waiting_for_lift
        e = self.counter.update(now, sample.accel[1])
        if waiting and not self.counter.waiting_for_lift:
            self.say(f"lift at {now:.3f} s: counting" if self.counter.lift_t is not None else
                     f"no lift within {self.lift_timeout_s:g} s of the fist: counting every dip")
        if e is not None and e.kind == "reject":
            events.append(("reject", e.t, "before lift"))
        elif e is not None and e.kind == "predict":
            self.t3, self.shoot_t = e.t, e.shoot_t
            events.append(("beat", e.t, 3, e.shoot_t))
        elif e is not None and e.index < 3:
            self.t3 = None  # a new round has begun: the last one's SHOOT is no longer awaited
            events.append(("beat", e.t, e.index, None))
        elif e is not None and self.t3 is not None:  # dip 4
            events.append(self._shoot(e.t, now))
        if (self.t3 is not None and TWIST_FROM_S <= now - self.t3 <= TWIST_TO_S
                and math.hypot(*sample.gyro) > SHOOT_GYRO_DPS):
            events.append(self._shoot(now, now))
        return events

    def _shoot(self, t, detected):
        self.t3 = None  # once per round
        return ("shoot", t, max(detected, self.shoot_t))

    # --- The interface of audio/sources.py -------------------------------------------

    def start(self):
        """Read the IMU in a background thread until stop()."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="imu", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        self.source.close()
        rate = f"{self.rate_hz:.0f} Hz" if self.rate_hz else "-- Hz"
        self.say(f"read at {rate} over the last second, {self.errors} I2C errors")

    def get(self, timeout):
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None

    # --- The background thread ---------------------------------------------------------

    def _run(self):
        next_ns = time.monotonic_ns()
        while not self._stop.is_set():
            try:
                sample = self.source.read()
            except OSError:  # an I2C error: count it, keep going
                self.errors += 1
                time.sleep(I2C_ERROR_PAUSE_S)
                continue
            self._count(sample.t_ns)
            for event in self.step(sample):
                self.events.put(event)
            next_ns += PERIOD_NS
            wait_ns = next_ns - time.monotonic_ns()
            if wait_ns > 0:
                time.sleep(wait_ns / 1e9)
            elif wait_ns < -PERIOD_NS:  # a whole tick late: carry on from now, don't rush
                next_ns = time.monotonic_ns()

    def _count(self, t_ns):
        self._times.append(t_ns)
        while t_ns - self._times[0] > RATE_WINDOW_NS:
            self._times.popleft()
        if t_ns > self._times[0]:
            self.rate_hz = (len(self._times) - 1) * 1e9 / (t_ns - self._times[0])

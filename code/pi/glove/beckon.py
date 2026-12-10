"""The duel's challenge (main.py --start duel): the human turns the palm up and
beckons the hand - "come here" - with the glove on.

    PalmUp     the glove IMU's accel vector within PALM_UP_DEG of the palm-up
               vector from tools/calibrate_palm.py, held PALM_UP_HOLD_S
    Beckon     while the palm is up, both flex channels (calibrated 0 open .. 1
               closed) go bent (above BENT_ABOVE) then open (below OPEN_BELOW),
               BECKONS times within BECKON_WITHIN_S. A curl counts once: it is bent
               until both fingers are open again (hysteresis), and the count starts
               afresh after a beckon or when the palm turns away.
    Challenge  both, on the newest IMU sample and glove reading: update(now) is
               True once, when the beckon is seen. The game calls it each tick.

Times are the game's clock (seconds), so the tests can use a SimClock.
"""

import math
from collections import deque

from glove.flex import FINGERS

PALM_UP_DEG = 35.0     # palm up: the accel this close to the calibrated palm-up vector...
PALM_UP_HOLD_S = 0.3   # ...for this long
BENT_ABOVE = 0.6       # a curl: both fingers above this...
OPEN_BELOW = 0.3       # ...then both below this
BECKONS = 2            # curls...
BECKON_WITHIN_S = 2.5  # ...within this long (from the first curl's start to the last's end)


def angle_deg(a, b):
    """The angle between two 3-vectors, in degrees (180 if either is zero)."""
    na, nb = math.hypot(*a), math.hypot(*b)
    if na == 0 or nb == 0:
        return 180.0
    cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class PalmUp:
    """Is the palm up, and has it been for PALM_UP_HOLD_S?"""

    def __init__(self, palm_up):
        self.vector = tuple(palm_up)
        self.since = None  # when the palm turned up (None while it isn't)

    def update(self, t, accel):
        if angle_deg(accel, self.vector) >= PALM_UP_DEG:
            self.since = None
            return False
        if self.since is None:
            self.since = t
        return t - self.since >= PALM_UP_HOLD_S


class Beckon:
    """Counts the curls of both fingers while the palm is up."""

    def __init__(self):
        self.bent_at = None   # when the curl in progress went bent (None: not bent)
        self.curls = deque()  # when each counted curl went bent

    def update(self, t, palm_up, bends):
        """bends: (index, ring), 0 open .. 1 closed (None if a finger is faulty).
        True once, when the last curl of a beckon opens."""
        if not palm_up or bends is None or None in bends:
            self.bent_at = None
            self.curls.clear()
            return False
        if self.bent_at is None:
            if all(b > BENT_ABOVE for b in bends):
                self.bent_at = t
            return False
        if all(b < OPEN_BELOW for b in bends):  # the curl is done
            self.curls.append(self.bent_at)
            self.bent_at = None
            while self.curls and t - self.curls[0] > BECKON_WITHIN_S:
                self.curls.popleft()
            if len(self.curls) >= BECKONS:
                self.curls.clear()
                return True
        return False


class Challenge:
    """Has the human beckoned? imu: anything with latest() -> ImuSample (ImuBeats);
    glove: latest() -> GloveReading (glove.flex.Glove); palm_up: the calibrated
    palm-up accel vector (the glove calibration's palm_up)."""

    def __init__(self, imu, glove, palm_up):
        self.imu, self.glove = imu, glove
        self.palm_up = palm_up
        self.palm, self.beckon = PalmUp(palm_up), Beckon()

    def reset(self):
        """Forget any beckon in progress (a new match: the human beckons again)."""
        self.palm, self.beckon = PalmUp(self.palm_up), Beckon()

    def update(self, now):
        """True once, at the moment the beckon is complete."""
        sample, reading = self.imu.latest(), self.glove.latest()
        up = sample is not None and self.palm.update(now, sample.accel)
        bends = None if reading is None else tuple(reading.bends[f] for f in FINGERS)
        return self.beckon.update(now, up, bends)

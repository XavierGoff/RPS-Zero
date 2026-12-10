"""Count arm pumps from the IMU, and predict when SHOOT lands.

Feed it every IMU sample (200 Hz) with PumpCounter.update(t_s, ay_g). Each
pump shows as a dip in accel y. The counter works on s = -ay, so a dip is a
peak in s. Hysteresis: s rising above ON_G arms the counter, and s falling back
below OFF_G releases it. The dip's time is the time of the largest s while
armed, so a dip is only reported once it is released (a few tens of ms after
its deepest point).

Rounds: the human pumps three times and throws on the fourth beat. A dip more
than ROUND_GAP_S after the one before starts a new round. Dip 2 must come
BEAT_MIN_S to BEAT_MAX_S after dip 1, and the gap from dip 2 to dip 3 must be
within BEAT_TOLERANCE of the gap from dip 1 to dip 2. If dip 3 misses that but
is still BEAT_MIN_S to BEAT_MAX_S after dip 2, dip 1 was a stray (such as the
arm resetting before a round): dips 2 and 3 become the round's dips 1 and 2.
Otherwise the newest dip starts the round again. The 3rd dip predicts SHOOT
one beat later: shoot_t = t3 + (t3 - t1) / 2. Many people twist the wrist on
SHOOT rather than pumping a fourth time, so the prediction never waits for a
4th dip. If one comes, it is reported as dip 4.

Lift first (PumpCounter(lift_first=True): ImuBeats after restart(), the fist, with
main.py --count-start lift). People lift the arm before the first pump, so the
counter starts DISARMED and arms at a lift: s below LIFT_G for LIFT_MIN_S, the top
of the arm's upward swing (it slows, then falls). The first dip after the lift is
dip 1; a dip before it (a small wobble as the fist closes) is a "reject" event and
counts for nothing. With no lift within lift_timeout_s of the first sample, it arms
anyway and counts every dip, as before. Once armed, nothing else changes.

The numbers, from the five pump logs (data/imu/imu_pump_*.csv: 56 dips that started a
real round, and 24 that started none and had no lift before them, which is what a
pre-lift wobble looks like):
  - before 55 of the real dip 1s, s was below -0.15 g for 5-51 samples in a row
    (20-250 ms, median 125; one sample every 5 ms), its lowest -0.21 to -1.37 g
    (median -0.65), 0.07-0.23 s before the dip. (The 56th had no lift: a 5th pump
    straight after a round's SHOOT.)
  - before a wobble, s was below -0.15 g for at most one sample, its lowest -0.17 g;
    the wobbles' own dips peaked at 1.5-4.0 g (median 2.1), as deep as real pumps.
  - at rest s is +0.26 to +0.33 g (gravity): nowhere near LIFT_G.
So 3 samples in a row (10 ms) below -0.15 g: above the wobbles' 1, below the lifts'
5. The gyro mostly agrees (its peak in the lift: 56-160 deg/s, median 100; in the
wobbles median 23, but up to 104), and which axis it is depends on how the IMU is
mounted, so the counter keeps to accel y.

Standard library only. Try it: python tools/pump_eval.py data/imu/imu_pump_normal.csv
"""

from dataclasses import dataclass

ON_G = 1.5             # arm when s = -ay rises above this
OFF_G = 0.9            # release (the dip is over) when s falls below this
REFRACTORY_S = 0.150   # after a dip's deepest point, ignore new dips for this long
ROUND_GAP_S = 1.0      # a dip this long after the one before starts a new round
BEAT_MIN_S = 0.25      # the shortest dip 1 -> dip 2 gap that counts as a beat
BEAT_MAX_S = 0.9       # the longest one
BEAT_TOLERANCE = 0.35  # dip 2 -> dip 3 must be within +-35% of dip 1 -> dip 2
ROUND_DIPS = 4         # three pumps and SHOOT: a dip after the 4th starts a new round
LIFT_G = -0.15         # lift first: a lift is s below this (the top of the upward swing)...
LIFT_MIN_S = 0.010     # ...for at least this long (3 samples): see the numbers above


@dataclass(frozen=True)
class PumpEvent:
    kind: str       # "dip", "predict" for the round's 3rd dip (which is a dip too), or
                    # "reject": a dip before the lift (lift first), which counts for nothing
    index: int      # which dip of the round: 1, 2, 3 (always "predict") or 4; 0 for "reject"
    t: float        # the dip's time: its deepest point, in s (the clock passed to update)
    beat_s: float   # the round's beat so far (t3 - t1) / 2 from dip 3 on; None for dip 1
    shoot_t: float  # on "predict": when SHOOT should land; otherwise None


class PumpCounter:
    """lift_first: DISARMED until a lift (see the top); lift_timeout_s: arm anyway this
    long after the first sample if no lift has come (None: wait for the lift)."""

    def __init__(self, lift_first=False, lift_timeout_s=None):
        self.armed = False
        self.peak_s = self.peak_t = None   # the largest s so far while armed, and its time
        self.quiet_until = float("-inf")   # the refractory period ends here
        self.round = []                    # the dip times of the current round
        self.waiting_for_lift = lift_first  # DISARMED: dips are rejected until a lift
        self.lift_timeout_s = lift_timeout_s
        self.first_t = None                # lift first: the first sample's time
        self.below_since = None            # s has been below LIFT_G since this sample
        self.lift_t = None                 # when the lift was seen
        self.lift_timed_out = False        # no lift came: armed by lift_timeout_s

    def update(self, t_s, ay_g):
        """One IMU sample. Returns a PumpEvent when a dip ends, otherwise None."""
        s = -ay_g
        if self.waiting_for_lift:
            self._watch_for_lift(t_s, s)
        if not self.armed:
            if s > ON_G and t_s >= self.quiet_until:
                self.armed, self.peak_s, self.peak_t = True, s, t_s
            return None
        if s > self.peak_s:
            self.peak_s, self.peak_t = s, t_s
        if s >= OFF_G:
            return None
        self.armed = False
        self.quiet_until = self.peak_t + REFRACTORY_S
        if self.waiting_for_lift:  # the dip ended with no lift yet: a wobble, not a pump
            return PumpEvent("reject", 0, self.peak_t, None, None)
        return self._dip(self.peak_t)

    def _watch_for_lift(self, t, s):
        """Lift first: arm once s has stayed below LIFT_G for LIFT_MIN_S, or at the
        timeout."""
        if self.first_t is None:
            self.first_t = t
        if s >= LIFT_G:
            self.below_since = None
        elif self.below_since is None:
            self.below_since = t
        if self.below_since is not None and t - self.below_since >= LIFT_MIN_S - 1e-6:
            self.waiting_for_lift, self.lift_t = False, t  # (1e-6: float slack)
        elif self.lift_timeout_s is not None and t - self.first_t >= self.lift_timeout_s:
            self.waiting_for_lift, self.lift_timed_out = False, True

    def _dip(self, t):
        """Add a dip at time t to the round (or start a new one) and say what it was."""
        r = self.round
        if not r or t - r[-1] > ROUND_GAP_S or len(r) == ROUND_DIPS:
            fits = False                              # a new round
        elif len(r) == 1:
            fits = BEAT_MIN_S <= t - r[0] <= BEAT_MAX_S
        elif len(r) == 2:
            beat = r[1] - r[0]
            fits = abs((t - r[1]) - beat) <= BEAT_TOLERANCE * beat
            if not fits and BEAT_MIN_S <= t - r[1] <= BEAT_MAX_S:
                del r[0]                              # dip 1 was a stray: dip 2 becomes dip 1
                fits = True
        else:
            fits = True                               # dip 4: SHOOT, when it shows
        if fits:
            r.append(t)
        else:
            r[:] = [t]
        n = len(r)
        if n == 1:
            return PumpEvent("dip", 1, t, None, None)
        if n == 2:
            return PumpEvent("dip", 2, t, r[1] - r[0], None)
        beat = (r[2] - r[0]) / 2
        if n == 3:
            return PumpEvent("predict", 3, t, beat, r[2] + beat)
        return PumpEvent("dip", 4, t, beat, None)

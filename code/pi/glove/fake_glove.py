"""FakeGlove: a pretend glove for the dry run, with the ADS1115's read_volts().

It plays a script of throws: paper, rock, scissors, paper, ... each held for
0.8-1.2 s. Forming the next shape takes 100-200 ms (a smooth ramp, a new length
each time), and each throw bends the fingers a little differently. Bends become
volts the way the real divider does it: the voltage falls as a finger bends
(OPEN_V straight, FIST_V in a fist), plus a few mV of noise, in whole ADC counts.
Each read waits one ADS1115 conversion (1/860 s), so the sample rate is close to
the real one too. flex.py and tools/glove_live.py can't tell it from the chip.

The tests pass conversion_s=0 and their own clock (now_ns), so they run at once
and every time in them is exact.

fault=(finger, kind) breaks that finger: kind "disconnected" (~0.02 V: the 47k
pulls the input to 0 V) or "no_resistor" (~3.28 V: it floats up to 3.3 V). With
fault_every_s the fault comes and goes: it is there for fault_for_s in the
middle of every fault_every_s. lag_ms={"index": 40} starts that finger's part
of every move 40 ms late, so the ring leads (real fingers don't all move at
once). hold(shape) stops the script and holds a shape, for a dry-run
calibration ("open your hand", "make a fist").
"""

import random
import time
from dataclasses import dataclass

from glove.flex import CHANNELS

OPEN_V = 2.15    # a straight finger: 3.3 V * 47k / (47k + 25k flex)
FIST_V = 1.10    # a finger bent as in a fist (flex ~95k)
NOISE_V = 0.003  # the noise on every reading (standard deviation)
VOLTS_PER_COUNT = 4.096 / 32768  # the ADS1115 reports whole counts of 125 uV
FAULT_V = {"disconnected": 0.02, "no_resistor": 3.28}

BENT = {"paper": {"index": False, "ring": False},  # which fingers each shape bends
        "rock": {"index": True, "ring": True},
        "scissors": {"index": False, "ring": True}}
SCRIPT = ("paper", "rock", "scissors")  # played in this order, over and over
FINGER_ON = {channel: finger for finger, channel in CHANNELS.items()}  # 0 -> "index"


@dataclass
class Move:
    """One throw: from from_bends, ramp to to_bends over ramp_ns, starting at start_ns."""
    shape: str
    start_ns: int
    ramp_ns: int
    end_ns: int | None  # when the next move starts (None: held until told otherwise)
    from_bends: dict    # {finger: bend}, 0 = straight .. 1 = as in a fist
    to_bends: dict


class FakeGlove:
    """A pretend glove with read_volts(channel), like ADS1115."""

    def __init__(self, seed=None, conversion_s=1 / 860, fault=None, fault_every_s=None,
                 fault_for_s=2.0, lag_ms=None, now_ns=time.monotonic_ns):
        if fault and (fault[0] not in CHANNELS or fault[1] not in FAULT_V):
            raise ValueError(f"fault must be (finger, kind) with a finger in {tuple(CHANNELS)} "
                             f"and a kind in {tuple(FAULT_V)}, not {fault!r}")
        self.script_rng = random.Random(seed)  # the script, the same at any sample rate
        self.noise_rng = random.Random(None if seed is None else seed + 1)
        self.conversion_s = conversion_s
        self.fault, self.fault_every_s, self.fault_for_s = fault, fault_every_s, fault_for_s
        self.lag_ns = {finger: int(ms * 1e6) for finger, ms in (lag_ms or {}).items()}
        self.now_ns = now_ns
        self.t0 = now_ns()
        self.scripted = True  # False once hold() takes over
        first = self._bends("paper")
        self.moves = [Move("paper", self.t0, 0, self.t0 + self._hold_ns(), first, first)]

    def read_volts(self, channel):
        """The volts on input A<channel> now (A0 = index, A1 = ring)."""
        if channel not in FINGER_ON:
            raise ValueError(f"the fake glove has fingers on A0 and A1 only, not A{channel}")
        if self.conversion_s:
            time.sleep(self.conversion_s)  # an ADS1115 conversion takes this long
        t = self.now_ns()
        finger = FINGER_ON[channel]
        if self._faulty(finger, t):
            volts = FAULT_V[self.fault[1]]
        else:
            volts = OPEN_V + self.bends_at(t)[finger] * (FIST_V - OPEN_V)
        volts += self.noise_rng.gauss(0, NOISE_V)
        return round(volts / VOLTS_PER_COUNT) * VOLTS_PER_COUNT

    def bends_at(self, t_ns):
        """{finger: bend} at t_ns, from the script."""
        while self.scripted and t_ns >= self.moves[-1].end_ns:  # write the script as we go
            self._next_move()
        move = next((m for m in reversed(self.moves) if m.start_ns <= t_ns), self.moves[0])
        bends = {}
        for finger, to in move.to_bends.items():
            start = move.start_ns + self.lag_ns.get(finger, 0)  # a lagging finger starts late
            progress = 1.0 if move.ramp_ns == 0 else (t_ns - start) / move.ramp_ns
            progress = max(0.0, min(1.0, progress))
            ease = progress * progress * (3 - 2 * progress)  # starts and stops gently, like a finger
            bends[finger] = move.from_bends[finger] + ease * (to - move.from_bends[finger])
        return bends

    def hold(self, shape):
        """Stop the script: form `shape` now (in 100-200 ms) and keep it."""
        t = self.now_ns()
        now_bends = self.bends_at(t)
        self.scripted = False
        self.moves = [m for m in self.moves if m.start_ns <= t]
        self.moves.append(Move(shape, t, self._ramp_ns(), None, now_bends, self._bends(shape)))

    # --- Inside -----------------------------------------------------------------------

    def _next_move(self):
        last = self.moves[-1]
        shape = SCRIPT[(SCRIPT.index(last.shape) + 1) % len(SCRIPT)]
        ramp = self._ramp_ns()
        self.moves.append(Move(shape, last.end_ns, ramp, last.end_ns + ramp + self._hold_ns(),
                               last.to_bends, self._bends(shape)))

    def _bends(self, shape):
        """This throw's bends: a bent finger 0.85-1.0, a straight one 0.0-0.1."""
        return {finger: self.script_rng.uniform(0.85, 1.0) if bent
                else self.script_rng.uniform(0.0, 0.1)
                for finger, bent in BENT[shape].items()}

    def _ramp_ns(self):
        return int(self.script_rng.uniform(0.100, 0.200) * 1e9)

    def _hold_ns(self):
        return int(self.script_rng.uniform(0.8, 1.2) * 1e9)

    def _faulty(self, finger, t_ns):
        if self.fault is None or self.fault[0] != finger:
            return False
        if self.fault_every_s is None:
            return True
        phase = (t_ns - self.t0) / 1e9 % self.fault_every_s
        fine_s = (self.fault_every_s - self.fault_for_s) / 2  # fine before and after the fault
        return fine_s <= phase < fine_s + self.fault_for_s

"""main.py --count-start: after the fist (ImuBeats.restart()), beat 1 is the first pump
after the arm is lifted ("lift", the default), or the first dip at all ("immediate").

The synthetic arm is shaped on the logs (glove/pump.py's numbers): at rest s = -ay is
+0.27 g; a wobble is a dip with no lift before it; a lift is a trough of s, to -0.6 g
over 0.2 s; every real pump is a trough and then a dip, as in the logs.

Run from pi/:  python -m unittest tests.test_count_start -v
"""

import contextlib
import csv
import io
import math
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

import main
from clock import SimClock
from glove.imu_beats import ImuBeats
from glove.mpu6500 import FakeMPU6500, ImuSample
from glove.pump import LIFT_G, LIFT_MIN_S, PumpCounter
from tests.helpers import make_game, play

HZ = 200
REST_AY = -0.27
WOBBLE_T, LIFT_T = 0.5, 1.0            # a wobble, then the lift's trough
PUMPS = [1.2, 1.7, 2.2]                # the real pumps (dips), each after a trough
SHOOT_T = 2.7                          # and a 4th dip: SHOOT
LOG = Path(__file__).resolve().parents[2] / "data" / "imu" / "imu_pump_normal.csv"


def quiet(message):
    pass


def bump(t, centre, width, height):
    """A raised cosine: height at centre, 0 more than width / 2 away."""
    if abs(t - centre) >= width / 2:
        return 0.0
    return height * 0.5 * (1 + math.cos(2 * math.pi * (t - centre) / width))


def arm(seconds=3.2, wobble=True, lift=True, seed=0):
    """(t, ay) at 200 Hz from the fist (t = 0): a wobble at WOBBLE_T (a 1.6 g dip, no
    lift before it), the lift's trough at LIFT_T, then each pump: a trough 0.25 s
    before it and its dip (3 g), and the 4th dip at SHOOT_T."""
    rng = random.Random(seed)
    out = []
    for i in range(int(seconds * HZ)):
        t = i / HZ
        s = -REST_AY + rng.gauss(0, 0.02)
        if wobble:
            s += bump(t, WOBBLE_T, 0.12, 1.6)
        if lift:
            s -= bump(t, LIFT_T, 0.2, 0.87)
        for dip in PUMPS[1:] + [SHOOT_T]:
            s -= bump(t, dip - 0.25, 0.2, 0.87)  # the arm going up again between pumps
        for dip in PUMPS + [SHOOT_T]:
            s += bump(t, dip, 0.12, 3.0)
        out.append((t, -s))
    return out


def imu_events(rows, count_start, lift_timeout_s=2.0):
    """The events ImuBeats gives for (t, ay) rows after restart() (the fist at t = 0)."""
    beats = ImuBeats(source=None, say=quiet, count_start=count_start,
                     lift_timeout_s=lift_timeout_s)
    beats.restart()
    events = []
    for t, ay in rows:
        events += beats.step(ImuSample(round(t * 1e9), (0.0, ay, 1.0), (0.0, 0.0, 0.0), 25.0))
    return events


def summary(events):
    """(kind, number or reason, time rounded to 50 ms) for each event: a dip's deepest
    sample can be one sample off its centre, with the noise."""
    return [(e[0], e[2] if e[0] != "shoot" else None, round(e[1] * 20) / 20) for e in events]


def still(seconds, dips=(), seed=0):
    """(t, ay) of an arm at rest, but for a dip (no lift before it) at each time."""
    rng = random.Random(seed)
    return [(i / HZ, REST_AY + rng.gauss(0, 0.02) - sum(bump(i / HZ, d, 0.12, 3.0) for d in dips))
            for i in range(int(seconds * HZ))]


class LiftFirst(unittest.TestCase):
    def test_a_wobble_then_the_lift_then_three_pumps(self):
        got = summary(imu_events(arm(), "lift"))
        self.assertEqual(got, [("reject", "before lift", WOBBLE_T),  # ignored, and said
                               ("beat", 1, 1.2), ("beat", 2, 1.7), ("beat", 3, 2.2),
                               ("shoot", None, SHOOT_T)])

    def test_immediate_still_counts_the_wobble(self):
        got = summary(imu_events(arm(), "immediate"))
        self.assertEqual(got[:3], [("beat", 1, WOBBLE_T), ("beat", 2, 1.2), ("beat", 3, 1.7)])

    def test_once_armed_the_beats_are_as_before(self):
        no_wobble = arm(wobble=False)
        self.assertEqual(summary(imu_events(no_wobble, "lift")),
                         summary(imu_events(no_wobble, "immediate")))

    def test_no_lift_within_the_timeout_counts_as_before(self):
        got = summary(imu_events(still(4.0, dips=[1.0, 3.2]), "lift", lift_timeout_s=2.0))
        self.assertEqual(got, [("reject", "before lift", 1.0),  # before the 2 s: rejected
                               ("beat", 1, 3.2)])  # after it, armed without a lift

    def test_the_lift_needs_three_samples_below_lift_g(self):
        self.assertEqual((LIFT_G, LIFT_MIN_S), (-0.15, 0.010))
        for below, armed in ((2, False), (3, True)):
            with self.subTest(samples=below):
                counter = PumpCounter(lift_first=True)
                for i in range(10):
                    s = -0.4 if 3 <= i < 3 + below else 0.27
                    counter.update(i / HZ, -s)
                self.assertEqual(not counter.waiting_for_lift, armed)

    def test_the_counter_alone_is_as_before(self):
        rows = arm()
        plain, immediate = PumpCounter(), PumpCounter(lift_first=False)
        self.assertEqual([plain.update(t, ay) for t, ay in rows],
                         [immediate.update(t, ay) for t, ay in rows])

    def test_imu_fake_lifts_between_its_pumps(self):
        ticks = iter(range(0, 10**12, 5_000_000))  # 200 Hz
        fake = FakeMPU6500(seed=1, pump_axis="y", pump_g=2.5, now_ns=lambda: next(ticks))
        beats = ImuBeats(fake, say=quiet, count_start="lift", lift_timeout_s=2.0)
        beats.restart()
        events = [e for _ in range(400) for e in beats.step(fake.read())]  # 2 s
        self.assertEqual([e[0] for e in events][:3], ["beat"] * 3)  # no rejects
        self.assertIsNotNone(beats.counter.lift_t)  # a lift, not the timeout


@unittest.skipUnless(LOG.exists(), "needs data/imu/imu_pump_normal.csv (not in git)")
class Recorded(unittest.TestCase):
    """imu_pump_normal.csv: a round ends 7.21 s, a stray dip at 8.63 s with no lift
    before it, then a round: lift, pumps at 9.91, 10.38 and 10.88 s. The fist at 8.0 s."""

    def events(self, count_start):
        with open(LOG, newline="") as f:
            rows = list(csv.DictReader(f))
        t0 = int(rows[0]["t_ns"])
        samples = [((int(r["t_ns"]) - t0) / 1e9, float(r["ay_g"])) for r in rows]
        found = imu_events([(t, ay) for t, ay in samples if 8.0 <= t <= 11.2], count_start)
        return [(e[0], e[2], round(e[1], 2)) for e in found]  # to 10 ms: a real recording

    def test_the_stray_dip_is_ignored_and_the_round_counts(self):
        self.assertEqual(self.events("lift")[:4], [("reject", "before lift", 8.63),
                                                   ("beat", 1, 9.91), ("beat", 2, 10.38),
                                                   ("beat", 3, 10.88)])

    def test_immediate_counts_the_stray(self):
        self.assertEqual(self.events("immediate")[0], ("beat", 1, 8.63))


class ThroughTheGame(unittest.TestCase):
    def test_the_reject_is_logged_and_beat_1_is_the_first_pump(self):
        events = imu_events(arm(), "lift")
        items = [(e[1] + 0.03, e) for e in events]  # each reported ~30 ms after its time
        g = make_game([(0.0, "rock", 0.95), (SHOOT_T + 0.03, "paper", 0.9)], items,
                      beat_source="IMU")
        play(g)
        self.assertTrue(any("IMU    dip ignored: before lift" in line for line in g.lines))
        self.assertEqual([round((t - 0.03) * 20) / 20 for t, _ in g.hand.pumps], PUMPS)
        self.assertEqual(len(g.log.rounds), 1)
        self.assertEqual(g.log.rounds[0].outcome, "win")


class TheFlag(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(io.StringIO()):
            return main.parse_args()

    def test_lift_by_default(self):
        self.assertEqual(self.parse().count_start, "lift")
        self.assertEqual(self.parse("--count-start", "immediate").count_start, "immediate")
        with self.assertRaises(SystemExit):
            self.parse("--count-start", "later")

    def test_make_beats_passes_it_on(self):
        for flag, expected in ((("--count-start", "immediate"), "immediate"), ((), "lift")):
            with self.subTest(flag=flag):
                args = self.parse("--beats", "imu-fake", *flag)
                beats = main.make_beats(args, FakeMPU6500(pump_axis="y", pump_g=2.5),
                                        SimClock(), quiet)
                self.assertEqual((beats.count_start, beats.lift_timeout_s), (expected, 2.0))

    def test_the_demo_keeps_the_default(self):
        run_demo = (Path(__file__).resolve().parents[2] / "deploy" / "run_demo.sh").read_text(
            encoding="utf-8")
        self.assertNotIn("--count-start", run_demo)


if __name__ == "__main__":
    unittest.main()

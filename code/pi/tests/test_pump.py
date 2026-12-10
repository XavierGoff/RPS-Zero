"""The arm-pump counter on synthetic accel y: clean rounds, a round with no 4th
dip, a stray dip between rounds, and fast and slow beats. No hardware needed.

Run from pi/:  python -m unittest tests.test_pump -v
"""

import math
import random
import unittest

from glove.pump import PumpCounter

HZ = 200
REST_AY = -0.27   # accel y with the hand still (about what the logs show)
DEPTH_G = 3.0     # how far a pump dips below that
WIDTH_S = 0.12    # how long a dip lasts


def accel_y(dip_times, seconds, seed=0):
    """(t, ay) samples at 200 Hz: a raised-cosine dip at each time, plus a little noise."""
    rng = random.Random(seed)
    samples = []
    for i in range(int(seconds * HZ)):
        t = i / HZ
        ay = REST_AY + rng.gauss(0, 0.02)
        for d in dip_times:
            if abs(t - d) < WIDTH_S / 2:
                ay -= DEPTH_G * 0.5 * (1 + math.cos(2 * math.pi * (t - d) / WIDTH_S))
        samples.append((t, ay))
    return samples


def events(samples):
    counter = PumpCounter()
    return [e for e in (counter.update(t, ay) for t, ay in samples) if e]


def beats(start, beat, n):
    return [start + k * beat for k in range(n)]


class TestPumpCounter(unittest.TestCase):
    def test_clean_four_dip_round(self):
        found = events(accel_y(beats(1.0, 0.5, 4), 4.0))
        self.assertEqual([(e.kind, e.index) for e in found],
                         [("dip", 1), ("dip", 2), ("predict", 3), ("dip", 4)])
        for e, t in zip(found, beats(1.0, 0.5, 4)):
            self.assertAlmostEqual(e.t, t, delta=0.006)  # the deepest point, to a sample or so
        predict = found[2]
        self.assertAlmostEqual(predict.beat_s, 0.5, delta=0.006)
        self.assertAlmostEqual(predict.shoot_t, 2.5, delta=0.01)

    def test_three_dips_still_predict(self):
        found = events(accel_y(beats(1.0, 0.5, 3), 4.0))  # SHOOT is a wrist twist: no 4th dip
        self.assertEqual([(e.kind, e.index) for e in found],
                         [("dip", 1), ("dip", 2), ("predict", 3)])
        self.assertAlmostEqual(found[2].shoot_t, 2.5, delta=0.01)

    def test_stray_dip_between_rounds_is_ignored(self):
        dips = beats(1.0, 0.5, 4) + [4.0] + beats(5.5, 0.5, 4)  # the stray 1.5 s from either round
        found = events(accel_y(dips, 8.0))
        predicts = [e for e in found if e.kind == "predict"]
        self.assertEqual(len(predicts), 2)
        self.assertAlmostEqual(predicts[0].shoot_t, 2.5, delta=0.01)
        self.assertAlmostEqual(predicts[1].shoot_t, 7.0, delta=0.01)
        stray = [e for e in found if abs(e.t - 4.0) < 0.01]
        self.assertEqual([(e.kind, e.index) for e in stray], [("dip", 1)])
        second = [e for e in found if e.t > 5.0]
        self.assertEqual([e.index for e in second], [1, 2, 3, 4])  # the stray didn't join it

    def test_stray_dip_just_before_a_round(self):
        # The arm resets 0.82 s before dip 1: 0.00 -> 0.82 is a beat, but 0.82 -> 1.30 is
        # not within 35% of it. 0.82 and 1.30 become dips 1 and 2, so SHOOT is predicted
        # on the 1.73 dip, not on the real SHOOT at 2.22.
        found = events(accel_y([0.00, 0.82, 1.30, 1.73, 2.22], 3.0))
        self.assertEqual([(e.kind, e.index) for e in found],
                         [("dip", 1), ("dip", 2), ("dip", 2), ("predict", 3), ("dip", 4)])
        predict = found[3]
        self.assertAlmostEqual(predict.t, 1.73, delta=0.006)
        self.assertAlmostEqual(predict.shoot_t, 2.185, delta=0.01)
        self.assertAlmostEqual(found[4].t, 2.22, delta=0.006)

    def test_fast_and_slow_beats(self):
        for beat in (0.35, 0.55):
            with self.subTest(beat=beat):
                found = events(accel_y(beats(1.0, beat, 4), 4.0))
                predict = [e for e in found if e.kind == "predict"]
                self.assertEqual(len(predict), 1)
                self.assertAlmostEqual(predict[0].beat_s, beat, delta=0.006)
                self.assertAlmostEqual(predict[0].shoot_t, 1.0 + 3 * beat, delta=0.01)


if __name__ == "__main__":
    unittest.main()

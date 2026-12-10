"""The IMU as the game's beat source: pump dips -> beats, a 4th dip or a wrist twist
-> one SHOOT, and a round through the Game. Synthetic samples as in test_pump.py.
No hardware needed.

Run from pi/:  python -m unittest tests.test_imu_beats -v
"""

import contextlib
import io
import sys
import unittest
from unittest import mock

import main
from control.state_machine import RESULT, THROWING
from glove.imu_beats import ImuBeats
from glove.mpu6500 import FakeMPU6500, ImuSample
from tests.helpers import make_game, play
from tests.test_pump import accel_y

TWIST_DPS = 600.0  # a wrist twist on SHOOT, for 30 ms
T1, BEAT = 1.0, 0.5
T3, SHOOT_T = T1 + 2 * BEAT, T1 + 3 * BEAT  # dip 3 at 2.0 s predicts SHOOT at 2.5 s


def quiet(message):
    pass


def samples(dips, seconds=4.0, twists=()):
    """ImuSamples at 200 Hz: accel y from test_pump.accel_y (a dip at each time) and
    the gyro still, except TWIST_DPS for 30 ms around each twist time."""
    out = []
    for t, ay in accel_y(dips, seconds):
        gyro_z = TWIST_DPS if any(abs(t - w) <= 0.015 for w in twists) else 0.0
        out.append(ImuSample(round(t * 1e9), (0.0, ay, 1.0), (0.0, 0.0, gyro_z), 25.0))
    return out


def timed_events(dips, **kwargs):
    """(when it was reported, event) for every event ImuBeats.step() gives."""
    beats = ImuBeats(source=None, say=quiet)
    return [(s.t_ns / 1e9, e) for s in samples(dips, **kwargs) for e in beats.step(s)]


def shoots(dips, **kwargs):
    return [e for _, e in timed_events(dips, **kwargs) if e[0] == "shoot"]


class Events(unittest.TestCase):
    def test_four_dips(self):
        found = [e for _, e in timed_events([T1, T1 + BEAT, T3, SHOOT_T])]
        self.assertEqual([(e[0], e[2]) for e in found[:3]], [("beat", 1), ("beat", 2), ("beat", 3)])
        self.assertEqual([e[3] for e in found[:2]], [None, None])
        self.assertAlmostEqual(found[2][3], SHOOT_T, delta=0.01)  # shoot_t on beat 3
        self.assertEqual([e[0] for e in found[3:]], ["shoot"])     # exactly one
        _, t, detected_at = found[3]
        self.assertAlmostEqual(t, SHOOT_T, delta=0.006)           # the 4th dip's deepest point
        self.assertGreaterEqual(detected_at, found[2][3])

    def test_three_dips_and_a_wrist_twist(self):
        found = shoots([T1, T1 + BEAT, T3], twists=[T3 + 0.45])
        self.assertEqual(len(found), 1)
        _, t, detected_at = found[0]
        self.assertAlmostEqual(t, T3 + 0.45 - 0.015, delta=0.006)  # the twist began
        # ...50 ms before SHOOT, while the fist is still the pump: not confirmed until SHOOT
        self.assertAlmostEqual(detected_at, SHOOT_T, delta=0.01)

    def test_a_twist_too_soon_after_dip_3_is_not_shoot(self):
        self.assertEqual(shoots([T1, T1 + BEAT, T3], twists=[T3 + 0.1]), [])

    def test_three_dips_and_nothing_else(self):
        self.assertEqual(shoots([T1, T1 + BEAT, T3]), [])


class ThroughTheGame(unittest.TestCase):
    def test_one_round(self):
        items = timed_events([T1, T1 + BEAT, T3, SHOOT_T])
        g = make_game([(0.9, "rock", 0.95), (SHOOT_T + 0.03, "paper", 0.9)], items,
                      beat_source="IMU")
        play(g)
        self.assertIn((THROWING, RESULT), [(old, new) for _, old, new in g.game.transitions])
        self.assertEqual(len(g.log.rounds), 1)
        r = g.log.rounds[0]
        self.assertEqual((r.decision.move, r.outcome), ("scissors", "win"))
        self.assertGreaterEqual(r.confirmed, r.pred)
        self.assertTrue(any("IMU" in line and "beat 3" in line for line in g.lines))


class BeatsFlag(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(io.StringIO()):
            return main.parse_args()

    def test_audio_by_default(self):
        args = self.parse()
        self.assertEqual((args.beats, args.audio), ("audio", ["live"]))
        self.assertIsNone(main.make_imu(args))

    def test_imu_fake_pumps_on_y(self):
        imu = main.make_imu(self.parse("--beats", "imu-fake"))
        self.assertIsInstance(imu, FakeMPU6500)
        self.assertEqual((imu.pump_axis, imu.pump_g), ("y", 2.5))

    def test_audio_only_with_audio_beats(self):
        with self.assertRaises(SystemExit):
            self.parse("--beats", "imu", "--audio", "live")

    def test_imu_without_the_chip_stops_with_a_hint(self):
        class NoChip:
            def __init__(self, **kwargs):
                self.dry_run = True

        with mock.patch("glove.mpu6500.MPU6500", NoChip), \
                self.assertRaisesRegex(SystemExit, "--beats imu-fake"):
            main.make_imu(self.parse("--beats", "imu"))


if __name__ == "__main__":
    unittest.main()

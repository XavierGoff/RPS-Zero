"""Rules that EVERY Hand must follow (see control/hand.py and control/README.md).

FakeHand is checked every run. RealHand is checked only when asked, on the Pi
with the hand connected - it WILL move:

    RPS_REAL_HAND=1 python -m unittest tests.test_hand_contract -v
"""

import os
import time
import unittest

from config import GESTURES, Config
from control.fake_hand import FakeHand
from control.hand import Hand

COMMAND_LIMIT_S = 0.020  # commands must start the motion and return within this


class HandContract:
    """The shared tests. A subclass gives make_hand() and mixes in unittest.TestCase."""

    def make_hand(self):
        raise NotImplementedError

    def setUp(self):
        self.hand = self.make_hand()

    def tearDown(self):
        self.hand.safe_stop()

    def timed(self, command, *args):
        start = time.perf_counter()
        command(*args)
        return time.perf_counter() - start

    def test_is_a_hand(self):
        self.assertIsInstance(self.hand, Hand)

    def test_commands_return_at_once(self):
        self.hand.start()
        for name, command, args in [("ready_pose", self.hand.ready_pose, ()),
                                    ("pump", self.hand.pump, ()),
                                    ("pump(down_s=0.2)", self.hand.pump, (0.2,)),
                                    ("shoot", self.hand.shoot, ()),
                                    ("beckon", self.hand.beckon, ()),
                                    ("dismiss", self.hand.dismiss, ()),
                                    *[(f"throw({g})", self.hand.throw, (g,)) for g in GESTURES],
                                    ("reset", self.hand.reset, ())]:
            with self.subTest(command=name):
                self.assertLess(self.timed(command, *args), COMMAND_LIMIT_S)

    def test_a_new_command_replaces_the_one_in_progress(self):
        self.hand.start()
        self.hand.ready_pose()
        self.hand.pump()
        self.hand.shoot()             # cuts off the pump
        self.hand.throw("paper")      # the fingers, during the stroke
        self.hand.throw("rock")       # cuts off the throw
        self.hand.ready_pose()        # cuts off that one too

    def test_throw_rejects_anything_but_a_gesture(self):
        self.hand.start()
        for bad in ("none", "lizard", "", "Rock", None):
            with self.subTest(gesture=bad):
                with self.assertRaises(ValueError):
                    self.hand.throw(bad)

    def test_move_times(self):
        for g in GESTURES:
            with self.subTest(gesture=g):
                seconds = self.hand.estimated_move_time_s(g)
                self.assertIsInstance(seconds, float)
                self.assertTrue(0 < seconds < 1.5, seconds)
                self.assertEqual(seconds, self.hand.estimated_move_time_s(g))
        with self.assertRaises(ValueError):
            self.hand.estimated_move_time_s("none")

    def test_move_times_need_no_hardware(self):
        # Asked before start(): it must not touch the servos.
        self.assertGreater(self.hand.estimated_move_time_s("rock"), 0)
        shoot_s = self.hand.estimated_shoot_time_s()
        self.assertIsInstance(shoot_s, float)
        self.assertTrue(0 < shoot_s < 1.5, shoot_s)
        beckon_s = self.hand.estimated_beckon_time_s()
        self.assertIsInstance(beckon_s, float)
        self.assertTrue(0 < beckon_s < 5, beckon_s)
        dismiss_s = self.hand.estimated_dismiss_time_s()
        self.assertIsInstance(dismiss_s, float)
        self.assertTrue(0 < dismiss_s < 5, dismiss_s)

    def test_safe_stop_before_start(self):
        self.hand.safe_stop()

    def test_safe_stop_mid_move_and_twice(self):
        self.hand.start()
        self.hand.ready_pose()
        self.hand.throw("scissors")
        self.hand.safe_stop()          # mid-move
        self.hand.safe_stop()          # and again


class TestFakeHand(HandContract, unittest.TestCase):
    def make_hand(self):
        return FakeHand(Config(fake_pose_s=0.05), say=lambda message: None)


@unittest.skipUnless(os.environ.get("RPS_REAL_HAND") == "1",
                     "set RPS_REAL_HAND=1 to test the real hand (it will move)")
class TestRealHand(HandContract, unittest.TestCase):
    def make_hand(self):
        from control.real_hand import RealHand
        return RealHand()


if __name__ == "__main__":
    unittest.main()

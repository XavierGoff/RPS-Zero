"""What the fakes do beyond the contract: scripted frames, freezes, keys, the
fake hand's timing, and the decision policies on their own."""

import random
import unittest
from pathlib import Path

from clock import SimClock
from config import Config
from control.decision import FixedOffsetPolicy, HoldPolicy, problem_with
from control.fake_hand import FakeHand
from vision.fake_vision import FakeVision, load_script
from vision.gesture import GesturePrediction

CONFIG = Config(seed=1)
DEMO_SCRIPT = Path(__file__).resolve().parent.parent / "vision" / "scripts" / "demo_190512.csv"


def quiet(message):
    pass


class ScriptedVision(unittest.TestCase):
    def setUp(self):
        self.clock = SimClock()
        script = [(1.0, "paper", 0.8), (2.0, "freeze", 0.9), (3.0, "scissors", 0.7)]
        self.vision = FakeVision("scripted", script, CONFIG, self.clock, t0=0.0, say=quiet)
        self.vision.start()

    def at(self, t):
        self.clock.advance_to(t)
        return self.vision.latest()

    def test_before_the_first_row_it_sees_none(self):
        self.assertEqual(self.at(0.5).label, "none")

    def test_frames_come_at_the_fake_fps_after_the_latency(self):
        p = self.at(1.5)
        self.assertEqual(p.label, "paper")
        self.assertEqual(p.confidence, 0.8)
        self.assertAlmostEqual(p.t_capture, 1.5 - CONFIG.fake_latency_ms / 1000, delta=1 / 120)
        self.assertAlmostEqual(p.t_capture * CONFIG.fake_fps, round(p.t_capture * CONFIG.fake_fps))

    def test_freeze_stalls_the_camera_until_the_next_row(self):
        frozen = self.at(2.5)
        self.assertEqual(frozen.label, "paper")
        self.assertLessEqual(frozen.t_capture, 2.0)
        self.assertEqual(self.at(2.9).t_capture, frozen.t_capture)   # no new frames
        self.assertIn("stale", problem_with(self.at(2.9), 2.9, CONFIG))
        self.assertEqual(self.at(3.5).label, "scissors")              # the camera is back

    def test_demo_script_loads(self):
        rows = load_script(DEMO_SCRIPT)
        self.assertEqual(rows[0], (0.0, "none", 0.95))
        self.assertIn((22.2, "freeze", 0.9), rows)


class KeyboardVision(unittest.TestCase):
    def test_keys_set_the_gesture_until_the_next_key(self):
        vision = FakeVision("keyboard", config=CONFIG, clock=SimClock(1.0), t0=0.0, say=quiet,
                            read_keys=False)
        vision.start()
        self.assertEqual(vision.latest().label, "none")
        vision.press("p")
        self.assertEqual(vision.latest().label, "paper")
        vision.press("x")                                             # not a gesture key
        self.assertEqual(vision.latest().label, "paper")
        vision.press("S")
        self.assertEqual(vision.latest().label, "scissors")


class FakeHandTiming(unittest.TestCase):
    def setUp(self):
        self.clock = SimClock()
        self.hand = FakeHand(CONFIG, self.clock, say=quiet)
        self.hand.start()

    def test_moves_take_their_time_but_return_at_once(self):
        self.hand.throw("scissors")
        self.assertEqual(self.clock.now(), 0.0)                       # returned without waiting
        self.assertTrue(self.hand.is_moving())
        self.clock.advance_to(0.31)
        self.assertFalse(self.hand.is_moving())
        self.assertEqual(self.hand.target, "scissors")

    def test_safe_stop_mid_throw_waits_until_still_at_rest(self):
        self.hand.throw("paper")
        self.clock.advance_to(0.1)                                    # mid-throw
        self.hand.safe_stop()
        self.assertFalse(self.hand.is_moving())
        self.assertEqual(self.hand.target, "REST")
        self.assertAlmostEqual(self.clock.now(), 0.1 + CONFIG.fake_pose_s)
        self.assertEqual(self.hand.history[-1][1], "release")


class Policies(unittest.TestCase):
    """The policies on their own, fed readings by hand. SHOOT predicted at 1.0 s.
    Each frame is seen 15 ms after it was captured."""

    def reading(self, label, t, confidence=0.9):
        return GesturePrediction.from_label(label, confidence, t)

    def see(self, policy, label, t):
        return policy.update(t + 0.015, self.reading(label, t))

    def test_hold_needs_the_gesture_for_hold_ms(self):
        policy = HoldPolicy(CONFIG, random.Random(1))       # 25 ms: 3 frames at 120 fps
        policy.start_round(pred=1.0)
        f = [0.95 + k / 120 for k in range(5)]              # capture times, 120 fps
        self.assertIsNone(self.see(policy, "paper", f[0]))
        self.assertIsNone(self.see(policy, "scissors", f[1]))   # breaks the run
        self.assertIsNone(self.see(policy, "scissors", f[2]))
        self.assertIsNone(self.see(policy, "scissors", f[2]))   # same frame again
        d = self.see(policy, "scissors", f[3])
        self.assertEqual((d.move, d.how),
                         ("rock", "scissors on 3 frames in a row (25 ms at 120 fps)"))
        self.assertIsNone(self.see(policy, "scissors", f[4]))   # only once

    def test_hold_stays_the_same_in_ms_when_the_frame_rate_changes(self):
        config = Config(seed=1, hold_ms=50)
        for fps, frames in ((120, 6), (60, 3)):             # 50 ms of frames
            policy = HoldPolicy(config, random.Random(1))
            policy.start_round(pred=1.0)
            for k in range(frames - 1):
                self.assertIsNone(self.see(policy, "scissors", 0.9 + k / fps))
            d = self.see(policy, "scissors", 0.9 + (frames - 1) / fps)
            self.assertEqual(d.how, f"scissors on {frames} frames in a row (50 ms at {fps} fps)")

    def test_hold_cannot_commit_before_it_knows_the_frame_rate(self):
        policy = HoldPolicy(Config(seed=1, hold_ms=1), random.Random(1))  # 1 frame is enough
        policy.start_round(pred=1.0)
        self.assertIsNone(self.see(policy, "paper", 0.95))   # but one frame has no frame rate
        self.assertIsNone(policy.fps())
        self.assertEqual(self.see(policy, "paper", 0.95 + 1 / 120).move, "scissors")

    def test_hold_ignores_the_fist_until_shoot_is_confirmed(self):
        policy = HoldPolicy(CONFIG, random.Random(1))       # rock: 100 ms, 12 frames at 120 fps
        policy.start_round(pred=1.0)
        f = [0.95 + k / 120 for k in range(24)]             # SHOOT is confirmed at f[12]
        for k in range(11):                                  # the pumping fist
            self.assertIsNone(self.see(policy, "rock", f[k]))
        self.assertIsNone(policy.first_readable)
        policy.shoot_confirmed(f[12])
        self.assertIsNone(self.see(policy, "rock", f[11]))   # captured before SHOOT
        for k in range(12, 23):                              # one frame short of the hold
            self.assertIsNone(self.see(policy, "rock", f[k]))
        d = self.see(policy, "rock", f[23])
        self.assertEqual(d.move, "paper")
        self.assertEqual(policy.first_readable, f[12])

    def test_fixed_reads_once_at_its_time(self):
        policy = FixedOffsetPolicy(CONFIG, random.Random(1))
        policy.start_round(pred=1.0)
        self.assertIsNone(policy.update(0.69, self.reading("rock", 0.68)))
        d = policy.update(0.70, self.reading("rock", 0.69))
        self.assertEqual((d.move, d.how), ("paper", "fixed time: rock"))


if __name__ == "__main__":
    unittest.main()

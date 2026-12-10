"""Rules that EVERY Vision must follow (see vision/gesture.py).

The FakeVision modes are checked every run. RealVision is checked only when
asked, on the Pi with the PS3 Eye plugged in:

    RPS_REAL_VISION=1 python -m unittest tests.test_vision_contract -v
"""

import math
import os
import time
import unittest

from vision.fake_vision import FakeVision
from vision.gesture import LABELS, GesturePrediction, Vision

FIRST_PREDICTION_WITHIN_S = 5.0  # after start(); a real model may take a moment to load
LATEST_LIMIT_S = 0.010           # latest() must not wait for the camera or the model
FRESH_S = 0.200                  # while running, readings must keep being this fresh


class VisionContract:
    """The shared tests. A subclass gives make_vision() and mixes in unittest.TestCase."""

    def make_vision(self):
        raise NotImplementedError

    def setUp(self):
        self.vision = self.make_vision()
        self.vision.start()

    def tearDown(self):
        self.vision.stop()

    def first_prediction(self):
        deadline = time.monotonic() + FIRST_PREDICTION_WITHIN_S
        while time.monotonic() < deadline:
            p = self.vision.latest()
            if p is not None:
                return p
            time.sleep(0.005)
        self.fail(f"no prediction within {FIRST_PREDICTION_WITHIN_S} s of start()")

    def test_is_a_vision(self):
        self.assertIsInstance(self.vision, Vision)

    def test_prediction_fields(self):
        p = self.first_prediction()
        self.assertIsInstance(p, GesturePrediction)
        self.assertIn(p.label, LABELS)
        self.assertEqual(set(p.probs), set(LABELS))
        for label, prob in p.probs.items():
            self.assertTrue(0 <= prob <= 1, f"{label}: {prob}")
        self.assertTrue(math.isclose(sum(p.probs.values()), 1, abs_tol=0.01))
        self.assertEqual(p.confidence, p.probs[p.label])
        self.assertEqual(p.probs[p.label], max(p.probs.values()))  # label = the most likely

    def test_latest_never_waits(self):
        self.first_prediction()
        for _ in range(50):
            start = time.perf_counter()
            self.vision.latest()
            self.assertLess(time.perf_counter() - start, LATEST_LIMIT_S)

    def test_t_capture_is_time_monotonic_and_fresh(self):
        self.first_prediction()
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            p = self.vision.latest()
            age = time.monotonic() - p.t_capture
            self.assertTrue(0 <= age < FRESH_S, f"reading {age * 1000:.0f} ms old: is t_capture "
                                                "from time.monotonic(), and is the camera running?")
            time.sleep(0.01)

    def test_t_capture_never_goes_back(self):
        last = self.first_prediction().t_capture
        for _ in range(30):
            time.sleep(0.01)
            t = self.vision.latest().t_capture
            self.assertGreaterEqual(t, last)
            last = t

    def test_stop_twice(self):
        self.vision.stop()
        self.vision.stop()


def quiet(message):
    pass


class TestFakeVisionRandom(VisionContract, unittest.TestCase):
    def make_vision(self):
        return FakeVision("random", say=quiet)


class TestFakeVisionScripted(VisionContract, unittest.TestCase):
    def make_vision(self):
        return FakeVision("scripted", [(0.0, "rock", 0.9), (0.15, "paper", 0.7)], say=quiet)


class TestFakeVisionKeyboard(VisionContract, unittest.TestCase):
    def make_vision(self):
        return FakeVision("keyboard", say=quiet, read_keys=False)  # no console in tests


@unittest.skipUnless(os.environ.get("RPS_REAL_VISION") == "1",
                     "set RPS_REAL_VISION=1 to test the real camera and model")
class TestRealVision(VisionContract, unittest.TestCase):
    def make_vision(self):
        from vision.real_vision import RealVision
        return RealVision()


if __name__ == "__main__":
    unittest.main()

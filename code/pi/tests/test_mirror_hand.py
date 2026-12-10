"""tools/mirror_hand.py: which glove readings make the hand throw, and what.
FakeHand on a SimClock, made-up glove readings. No hardware needed.

Run from pi/:  python -m unittest tests.test_mirror_hand -v
"""

import dataclasses
import sys
import unittest
from pathlib import Path

from clock import SimClock
from control.fake_hand import FakeHand
from tests.helpers import glove_reading

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from mirror_hand import Mirror  # noqa: E402


def quiet(message):
    pass


def decided(shape):
    """A reading of `shape` that has held for its hold time."""
    r = glove_reading(shape)
    return dataclasses.replace(r, decided_ns=r.t_ns)


def mirror(*readings, counter=False):
    """A fresh Mirror on a FakeHand, fed these readings. Returns (mirror, hand commands)."""
    hand = FakeHand(clock=SimClock(), say=quiet)
    m = Mirror(hand, counter)
    for r in readings:
        m.update(r)
    return m, [c for _, c in hand.history if c.startswith("throw")]


class TestMirror(unittest.TestCase):
    def test_copies_the_glove(self):
        _, throws = mirror(decided("rock"), decided("paper"), decided("scissors"))
        self.assertEqual(throws, ["throw(rock)", "throw(paper)", "throw(scissors)"])

    def test_counter_throws_what_beats_it(self):
        _, throws = mirror(decided("rock"), decided("paper"), decided("scissors"), counter=True)
        self.assertEqual(throws, ["throw(paper)", "throw(scissors)", "throw(rock)"])

    def test_only_decided_readings(self):
        _, throws = mirror(glove_reading("paper"), None)  # not held long enough yet; no sample
        self.assertEqual(throws, [])

    def test_unknown_and_fault_hold_the_pose(self):
        m, throws = mirror(decided("rock"), decided("unknown"), decided("fault"),
                           glove_reading("fault"))
        self.assertEqual(throws, ["throw(rock)"])
        self.assertEqual(m.faults, 2)

    def test_no_repeat_throws(self):
        _, throws = mirror(decided("rock"), decided("rock"), glove_reading("fault"),
                           decided("unknown"), decided("rock"), decided("paper"), decided("paper"))
        self.assertEqual(throws, ["throw(rock)", "throw(paper)"])


if __name__ == "__main__":
    unittest.main()

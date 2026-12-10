"""Who judges the result (main.py --judge), and --vision off: the glove alone.

The default chant (tests/helpers.chant): SHOOT predicted at 2.5 s, confirmed at
2.58 s. The human pumps a fist from 0.9 s and shows their throw at 2.53 s.

Run from pi/:  python -m unittest tests.test_judge -v
"""

import contextlib
import io
import sys
import unittest
from unittest import mock

import main
from control.state_machine import RESULT, THROWING
from tests.helpers import RING_FAULT, chant, make_game, play
from vision.no_vision import NoVision

THROW_AT = 2.53
GLOVE_FIST = (0.9, "rock", 0.8, 0.9)


def judged_by(g):
    """Who the JUDGE line says judged: its message up to ": the human shows"."""
    line = next(line for line in g.lines if "JUDGE" in line)
    return line.split("JUDGE", 1)[1].split(": the human shows")[0].strip()


def parse(*argv):
    """main.parse_args() on argv; on a refusal, SystemExit carries argparse's message."""
    stderr = io.StringIO()
    with mock.patch.object(sys, "argv", ["main.py", *argv]), contextlib.redirect_stderr(stderr):
        try:
            return main.parse_args()
        except SystemExit:
            raise SystemExit(stderr.getvalue())


class VisionOff(unittest.TestCase):
    def test_the_glove_plays_a_round_alone(self):
        args = parse("--vision", "off", "--glove", "fake")
        self.assertEqual(args.judge, "glove")  # auto
        vision = main.make_vision(args, None, None, None)
        self.assertIsInstance(vision, NoVision)
        g = make_game([], chant()[0], vision=vision, judge=args.judge,
                      glove_rows=[GLOVE_FIST, (THROW_AT, "paper", 0.8, 0.9)])
        play(g)
        self.assertIn((THROWING, RESULT), [(old, new) for _, old, new in g.game.transitions])
        r = g.log.rounds[0]
        # the fist held past SHOOT - 150 ms: early rock, then the paper revises it in time
        self.assertEqual((r.decision.how, r.revised), ("early rock", "rock->paper"))
        self.assertEqual((r.final_decision.move, r.final_decision.fallback), ("scissors", ""))
        self.assertEqual((r.human_throw, r.result), ("paper 0.80", "win"))
        self.assertEqual(judged_by(g), "glove")

    def test_a_faulted_glove_is_unclear(self):
        g = make_game([], chant()[0], vision=NoVision(), judge="glove",
                      glove_rows=[(0.9, "fault", 1 / 3, 0.0)])
        play(g)  # no reading all round: the hand falls back, then nothing to judge on
        r = g.log.rounds[0]
        self.assertNotEqual(r.decision.fallback, "")
        self.assertEqual((r.result, r.outcome), ("unclear", "unclear"))
        self.assertEqual(r.human_throw, f"unclear (glove left out: ring: {RING_FAULT})")
        self.assertEqual(judged_by(g), "glove")


class EachJudge(unittest.TestCase):
    """At the judge, the camera sees paper 0.65 and the glove a sure scissors 0.95,
    so each judge sees something different."""

    def judged(self, judge, glove_throw=("scissors", 0.95, 0.9)):
        g = make_game([(0.9, "rock", 0.95), (THROW_AT, "paper", 0.65)], chant()[0],
                      glove_rows=[GLOVE_FIST, (THROW_AT, *glove_throw)], judge=judge)
        play(g)
        return g.log.rounds[0].human_throw, judged_by(g)

    def test_camera(self):
        self.assertEqual(self.judged("camera"), ("paper 0.65", "camera"))

    def test_glove(self):
        # 0.95 / (0.95 + 2 x the 0.05 floor)
        self.assertEqual(self.judged("glove"), ("scissors 0.90", "glove"))

    def test_fused(self):
        self.assertEqual(self.judged("fused"), ("scissors 0.66", "camera+glove"))

    def test_fused_with_the_glove_faulted_is_the_camera_alone(self):
        self.assertEqual(self.judged("fused", glove_throw=("fault", 1 / 3, 0.0)),
                         ("paper 0.65", f"camera (glove left out: ring: {RING_FAULT})"))


class JudgeFlag(unittest.TestCase):
    def test_auto(self):
        for argv, judge in [((), "camera"),
                            (("--glove", "fake"), "fused"),
                            (("--vision", "off", "--glove", "fake"), "glove"),
                            (("--glove", "fake", "--judge", "camera"), "camera")]:
            with self.subTest(argv=argv):
                self.assertEqual(parse(*argv).judge, judge)

    def test_refused(self):
        for argv, hint in [(("--judge", "glove"), "add --glove fake"),
                           (("--judge", "fused"), "add --glove fake"),
                           (("--vision", "off"), "add --glove fake"),
                           (("--vision", "off", "--glove", "fake", "--judge", "camera"),
                            "use --judge glove"),
                           (("--vision", "off", "--glove", "fake", "--judge", "fused"),
                            "use --judge glove")]:
            with self.subTest(argv=argv), self.assertRaisesRegex(SystemExit, hint):
                parse(*argv)


if __name__ == "__main__":
    unittest.main()

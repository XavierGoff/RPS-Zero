"""--play-test (control/play_test.py): the line per round, the question, the CSV,
the totals, and the after_round hook in state_machine.run.

The default chant (tests/helpers.chant): SHOOT predicted at 2.5 s, confirmed at
2.58 s. The scripted human pumps a fist (seen as rock), then shows paper just
after SHOOT, so the camera guesses paper and the hand throws scissors.
"""

import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import main
from control.decision import Decision
from control.play_test import FUSION_FIELDS, PlayTest, hand_result
from control.round_log import Round
from control.state_machine import run
from tests.helpers import chant, hand_commands, make_game
from vision.gesture import GesturePrediction

FIST = (0.9, "rock", 0.95)  # the pumping fist, from just before beat 1


class Answers:
    """Stands in for input(): gives the answers in turn (an exception is raised
    instead), notes each question, and can make each answer take a while."""

    def __init__(self, answers, clock=None, takes_s=0.0):
        self.answers, self.clock, self.takes_s = list(answers), clock, takes_s
        self.questions = []

    def __call__(self, question):
        self.questions.append(question)
        if not self.answers:
            raise AssertionError(f"asked more questions than expected: {question!r}")
        if self.clock is not None:
            self.clock.sleep(self.takes_s)  # the player thinking and typing
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def new_play_test(test, answers, clock=None, takes_s=0.0):
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)
    out = []
    ask = Answers(answers, clock, takes_s)
    pt = PlayTest("p01", Path(folder.name) / "results" / "play_test.csv", ask=ask, out=out.append)
    return pt, ask, out


def read_rows(pt):
    with open(pt.csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def play_with_test(test, script, audio_items, *answers, takes_s=0.0):
    """Run the whole game loop with a PlayTest answering `answers`."""
    g = make_game(script, audio_items)
    pt, ask, out = new_play_test(test, answers, g.clock, takes_s)
    run(g.game, g.audio, g.hand, g.vision, g.log, after_round=pt.after_round)
    return SimpleNamespace(g=g, pt=pt, ask=ask, out=out, rows=read_rows(pt))


class HandResult(unittest.TestCase):
    def test_every_pair(self):
        for move, throw, expected in [("paper", "rock", "win"), ("scissors", "paper", "win"),
                                      ("rock", "scissors", "win"), ("rock", "paper", "loss"),
                                      ("paper", "scissors", "loss"), ("scissors", "rock", "loss"),
                                      ("rock", "rock", "draw"), ("paper", "paper", "draw"),
                                      ("scissors", "scissors", "draw")]:
            self.assertEqual(hand_result(move, throw), expected, (move, throw))


class ARoundInTheGame(unittest.TestCase):
    def setUp(self):
        self.items, self.pred, _ = chant()
        self.script = [FIST, (self.pred + 0.03, "paper", 0.9)]

    def test_line_question_result_and_csv_row(self):
        t = play_with_test(self, self.script, self.items, "p")
        d = t.g.log.rounds[0].decision
        decided_ms = round((d.t - self.pred) * 1000)
        no_glove = {k: "" for k in FUSION_FIELDS if not k.startswith("cam_")}
        self.assertEqual(t.rows, [{
            "person": "p01", "round": "1", "vision_guess": "paper", "confidence": "0.90",
            "decided_vs_shoot_ms": str(decided_ms), "hand_move": "scissors",
            "real_throw": "paper", "correct": "yes", "result": "win", "note": "",
            "cam_p_rock": "0.033", "cam_p_paper": "0.900", "cam_p_scissors": "0.033",
            "cam_p_none": "0.033", **no_glove}])
        self.assertIn(f"ROUND 1  camera: PAPER (0.90)  ->  hand: SCISSORS  |  "
                      f"decided {decided_ms:+d} ms vs SHOOT", t.out)
        self.assertEqual(len(t.ask.questions), 1)
        self.assertIn("WIN for the hand", t.out[-1])
        self.assertIn("camera was right", t.out[-1])

    def test_camera_wrong_and_hand_loses(self):
        t = play_with_test(self, self.script, self.items, "rock")  # they really threw rock
        self.assertEqual((t.rows[0]["correct"], t.rows[0]["result"]), ("no", "loss"))
        self.assertIn("LOSS for the hand (scissors against your rock); the camera was wrong",
                      t.out[-1])

    def test_enter_skips_and_a_bad_answer_is_asked_again(self):
        t = play_with_test(self, self.script, self.items, "x", "")
        self.assertEqual(len(t.ask.questions), 2)
        self.assertIn("  type r, p or s (or just Enter to skip)", t.out)
        self.assertEqual((t.rows[0]["real_throw"], t.rows[0]["correct"], t.rows[0]["result"]),
                         ("", "", "skipped"))

    def test_fallback_says_why(self):
        t = play_with_test(self, [FIST, (self.pred, "none", 0.9)], self.items, "r")
        row, d = t.rows[0], t.g.log.rounds[0].decision
        self.assertEqual((row["vision_guess"], row["confidence"]), ("", ""))
        self.assertEqual(row["note"], "fallback: no gesture seen ('none')")
        self.assertEqual(row["correct"], "no")  # no guess is a wrong guess
        self.assertEqual(row["result"], hand_result(d.move, "rock"))
        self.assertTrue(any("camera: no usable guess (no gesture seen ('none'))" in line
                            and "(fallback)" in line for line in t.out))

    def test_aborted_round_is_logged_without_asking(self):
        items, _, _ = chant(fourth=None)  # silence instead of SHOOT
        t = play_with_test(self, self.script, items)  # no answers: must not ask
        self.assertEqual(t.ask.questions, [])
        self.assertIn("ROUND 1  ABORTED: no SHOOT heard in time", t.out)
        self.assertEqual((t.rows[0]["result"], t.rows[0]["note"]),
                         ("aborted", "no SHOOT heard in time"))

    def test_ctrl_c_at_the_question(self):
        t = play_with_test(self, self.script, self.items, KeyboardInterrupt())
        self.assertEqual(len(t.g.log.rounds), 1)  # the round is not logged twice
        self.assertEqual(hand_commands(t.g)[-2:], ["safe_stop", "release"])
        self.assertEqual(t.rows[0]["result"], "skipped")  # still in the CSV
        self.assertIn("rounds: 1 (1 played, 0 aborted, 1 skipped)", t.pt.summary()[1])


class AudioDuringTheQuestion(unittest.TestCase):
    """A chant heard while the player is still typing is thrown away."""

    def three_chants(self, takes_s):
        items, pred, _ = chant(start=1.0)  # round 1 is logged at ~3.9 s
        script = [FIST, (pred + 0.03, "paper", 0.9)]
        for start in (5.0, 9.0):
            items += chant(start=start)[0]
        return play_with_test(self, script, items, "p", "p", "p", takes_s=takes_s)

    def test_quick_answers_play_every_chant(self):
        self.assertEqual(len(self.three_chants(takes_s=0).g.log.rounds), 3)

    def test_a_chant_during_a_slow_answer_is_dropped(self):
        t = self.three_chants(takes_s=3.0)  # typing until ~6.9 s: the 5.0 s chant is over by then
        self.assertEqual([r.number for r in t.g.log.rounds], [1, 2])
        self.assertEqual(len(t.ask.questions), 2)


def fake_round(number, guess, move, decided_ms, fallback="", outcome="win", pred=10.0):
    """A logged Round, as the game would hand it over."""
    reading = GesturePrediction.from_label(guess or "none", 0.9, pred)
    d = Decision(move, reading, pred + decided_ms / 1000, "test", fallback)
    return Round(number, "hold", pred, decision=d, outcome=outcome)


class Totals(unittest.TestCase):
    def test_summary(self):
        pt, _, _ = new_play_test(self, ["p", "s", "r", ""])
        pt.after_round(fake_round(1, "paper", "scissors", -20))   # right, win
        pt.after_round(fake_round(2, "rock", "paper", 40))        # wrong, loss
        pt.after_round(fake_round(3, "", "rock", 200, fallback="low confidence (0.42)"))  # draw
        pt.after_round(Round(4, "hold", 10.0, outcome="no_shoot"))  # aborted: not asked
        pt.after_round(fake_round(5, "scissors", "rock", 10))     # skipped
        lines = pt.summary()
        self.assertIn("rounds: 5 (4 played, 1 aborted, 1 skipped)", lines[1])
        self.assertIn("camera accuracy   1/3 = 33% (its 1 fallbacks count as wrong)", lines[2])
        self.assertIn("hand win rate     1/3 = 33% (1 draws, 1 losses)", lines[3])
        self.assertIn("median +25 ms, worst (latest) +200 ms, over 4 rounds", lines[4])
        self.assertEqual([row["result"] for row in read_rows(pt)],
                         ["win", "loss", "draw", "aborted", "skipped"])

    def test_no_rounds(self):
        pt, _, _ = new_play_test(self, [])
        lines = pt.summary()
        self.assertIn("rounds: 0 (0 played, 0 aborted, 0 skipped)", lines[1])
        self.assertEqual(len(lines), 3)  # no accuracy or timing lines
        self.assertEqual(read_rows(pt), [])  # the CSV has its header


class Flags(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(io.StringIO()):
            return main.parse_args()

    def test_off_by_default(self):
        args = self.parse()
        self.assertFalse(args.play_test)
        self.assertIsNone(args.person)

    def test_play_test_with_real_vision(self):
        args = self.parse("--vision", "real", "--play-test", "--person", "p01")
        self.assertTrue(args.play_test)
        self.assertEqual(args.person, "p01")

    def test_refused(self):
        for argv in (["--play-test"],                                  # who is playing?
                     ["--person", "p01"],                              # without --play-test
                     ["--play-test", "--person", "p01", "--vision-mode", "keyboard"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self.parse(*argv)


if __name__ == "__main__":
    unittest.main()

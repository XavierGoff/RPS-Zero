"""The beat cue (main.py --cue, control/cue.py) and --quiet: ROCK, PAPER and SCISSORS
on beats 1-3 and SHOOT! at the predicted SHOOT time, each with a beep, then the
result in plain words; --quiet hides the log lines but not the cue. On a SimClock.

Run from pi/:  python -m unittest tests.test_cue -v
"""

import contextlib
import io
import sys
import unittest
from unittest import mock

import main
from clock import SimClock
from control.cue import Cue
from control.metronome import Metronome
from control.round_log import RoundLog
from tests.helpers import BEAT_DELAY, chant, make_game, play, play_metronome

SCRIPT = [(0.9, "rock", 0.95), (2.53, "paper", 0.9)]  # pumps a fist, shows paper after SHOOT
HAND_WINS = "YOU: paper   HAND: scissors   -> HAND WINS"


def word(line):
    """A big cue line's word ("==  R O C K  ==" and a beep -> "ROCK"); other lines as they are."""
    return line.strip("=\a ").replace(" ", "") if line.endswith("\a") else line


class WithTheMetronome(unittest.TestCase):
    def test_in_order_and_on_time(self):
        g = make_game(SCRIPT, [], beat_source="METRO", cue=True)
        play_metronome(g, Metronome(clock=g.clock))  # READY at 0 s, beats at 1.0, 1.5 and
        self.assertEqual([word(line) for _, line in g.cues],    # 2.0 s, SHOOT at 2.5 s
                         ["READY", "ROCK", "PAPER", "SCISSORS", "SHOOT!", HAND_WINS])
        times = [t for t, _ in g.cues]
        for t, expected in zip(times, (0.0, 1.0, 1.5, 2.0, 2.5)):
            self.assertAlmostEqual(t, expected)
        self.assertGreater(times[5], times[4])
        rock = g.cues[1][1]
        self.assertTrue(rock.startswith("=====") and "  R O C K  " in rock, rock)  # big, alone
        self.assertEqual([line.endswith("\a") for _, line in g.cues], [True] * 5 + [False])

    def test_ready_comes_two_beats_before_each_beat_1(self):
        for bpm in (120, 90):
            with self.subTest(bpm=bpm):
                g = make_game(SCRIPT, [], beat_source="METRO", cue=True)
                play_metronome(g, Metronome(bpm=bpm, clock=g.clock), rounds=2)
                ready = [t for t, line in g.cues if word(line) == "READY"]
                rock = [t for t, line in g.cues if word(line) == "ROCK"]
                self.assertEqual(len(ready), 2)
                for r, b in zip(ready, rock):
                    self.assertAlmostEqual(b - r, 2 * 60 / bpm)


class WithTheChant(unittest.TestCase):
    def test_shoot_at_the_predicted_time_not_at_beat_3(self):
        items, pred, confirmed = chant()  # beats at 1.0, 1.5 and 2.0 s, each heard 90 ms later
        g = make_game(SCRIPT, items, cue=True)
        play(g)
        self.assertEqual([word(line) for _, line in g.cues],
                         ["ROCK", "PAPER", "SCISSORS", "SHOOT!", HAND_WINS])
        times = [t for t, _ in g.cues]
        for t, beat in zip(times, (1.0, 1.5, 2.0)):
            self.assertAlmostEqual(t, beat + BEAT_DELAY)  # as each beat is heard
        self.assertGreaterEqual(times[3], pred)  # not when beat 3 came (2.09 s), but on the
        self.assertLessEqual(times[3], pred + g.config.poll_ms / 1000 + 1e-9)  # first tick at pred,
        self.assertLess(times[3], confirmed)     # before SHOOT is even confirmed

    def test_a_round_without_shoot_says_why(self):
        g = make_game(SCRIPT[:1], chant(fourth=None)[0], cue=True)  # silence after beat 3
        play(g)
        self.assertEqual([word(line) for _, line in g.cues][3:],
                         ["SHOOT!", f"NO RESULT: no SHOOT within {g.config.shoot_timeout_ms:.0f} "
                                    "ms of the predicted time"])

    def test_the_cue_changes_nothing_in_the_game(self):
        plain, cued = make_game(SCRIPT, chant()[0]), make_game(SCRIPT, chant()[0], cue=True)
        play(plain)
        play(cued)
        self.assertEqual(cued.hand.history, plain.hand.history)  # same commands, same times
        self.assertEqual(cued.game.transitions, plain.game.transitions)


class ResultLine(unittest.TestCase):
    def test_in_plain_words(self):
        lines = []
        cue = Cue(out=lines.append)
        cue.result("rock", "paper", "win")  # the result is the hand's
        cue.result("paper", "rock", "lose")
        cue.result("scissors", "scissors", "draw")
        cue.result(None, "paper", "unclear")
        self.assertEqual(lines, ["YOU: rock   HAND: paper   -> HAND WINS",
                                 "YOU: paper   HAND: rock   -> YOU WIN",
                                 "YOU: scissors   HAND: scissors   -> DRAW",
                                 "YOU: ?   HAND: paper   -> NO RESULT (your throw wasn't clear)"])


class Quiet(unittest.TestCase):
    def test_hides_the_log_lines_but_not_the_cue(self):
        loud = make_game(SCRIPT, chant()[0], cue=True)
        quiet = make_game(SCRIPT, chant()[0], cue=True, quiet=True)
        play(loud)
        play(quiet)
        self.assertTrue(any("STATE" in line for line in loud.lines))
        self.assertEqual(quiet.lines, [line for _, line in quiet.cues])  # only the cue...
        self.assertEqual(quiet.cues, loud.cues)                          # ...all of it, on time
        self.assertEqual(len(quiet.log.rounds), 1)                       # still logged (CSV)

    def test_errors_still_show(self):
        lines = []
        log = RoundLog(SimClock(), 0.0, out=lines.append, quiet=True)
        log.say("STATE", "IDLE -> LISTENING (beat 1)")
        log.say("ERROR", "hand.safe_stop() failed")
        self.assertEqual(len(lines), 1)
        self.assertIn("ERROR  hand.safe_stop() failed", lines[0])


class ReadyLine(unittest.TestCase):
    def test_says_what_to_do_for_each_beat_source(self):
        for source, says in [("AUDIO", "say 'rock, paper, scissors, shoot'"),
                             ("METRO", "the hand counts"), ("IMU", "pump your fist")]:
            with self.subTest(source=source):
                g = make_game(SCRIPT, [], beat_source=source)
                play(g)
                ready = next(line for line in g.lines if "] READY " in line)  # the tag, not the pose
                self.assertIn(says, ready)
                self.assertEqual(source == "AUDIO", "say 'rock" in ready)


class Flags(unittest.TestCase):
    def parse(self, *argv):
        """main.parse_args() on argv; a refusal's SystemExit carries argparse's message."""
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["main.py", *argv]), contextlib.redirect_stderr(stderr):
            try:
                return main.parse_args()
            except SystemExit:
                raise SystemExit(stderr.getvalue())

    def test_cue_on_by_default_only_with_the_metronome(self):
        for argv, cue in [((), "off"), (("--beats", "metronome"), "on"),
                          (("--beats", "imu-fake", "--cue", "on"), "on"),
                          (("--beats", "metronome", "--cue", "off"), "off")]:
            with self.subTest(argv=argv):
                self.assertEqual(self.parse(*argv).cue, cue)

    def test_quiet_needs_the_cue(self):
        self.assertTrue(self.parse("--beats", "metronome", "--quiet").quiet)
        self.assertFalse(self.parse("--beats", "metronome").quiet)
        with self.assertRaisesRegex(SystemExit, "add --cue on"):
            self.parse("--quiet")  # --beats audio: the cue is off


if __name__ == "__main__":
    unittest.main()

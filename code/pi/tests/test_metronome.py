"""The metronome beat source: its event times, a round through the Game, and the
--round-gap-s check. On a SimClock; no hardware needed.

Run from pi/:  python -m unittest tests.test_metronome -v
"""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import main
from clock import SimClock
from control.metronome import Metronome
from control.state_machine import RESULT, THROWING
from tests.helpers import make_game, play_metronome


class EventTimes(unittest.TestCase):
    def test_three_rounds_at_120_bpm(self):
        clock = SimClock()
        metro = Metronome(bpm=120, round_gap_s=3.0, clock=clock)
        metro.start()
        got = []
        for _ in range(15):
            event = metro.get(timeout=10)
            self.assertAlmostEqual(clock.now(), event[1])  # given out at its own time
            got.append(event)
        expected = []
        for beat_1 in (1.0, 5.5, 10.0):  # two beats after start, then 3 beats + 3 s gap apart
            shoot_t = beat_1 + 1.5
            expected += [("ready", beat_1 - 1.0, beat_1),  # READY two beats before beat 1
                         ("beat", beat_1, 1, None), ("beat", beat_1 + 0.5, 2, None),
                         ("beat", beat_1 + 1.0, 3, shoot_t), ("shoot", shoot_t, shoot_t)]
        self.assertEqual(len(got), len(expected))
        for g, e in zip(got, expected):
            self.assertEqual(g[0], e[0])
            for a, b in zip(g[1:], e[1:]):
                if b is None:
                    self.assertIsNone(a)
                else:
                    self.assertAlmostEqual(a, b)

    def test_nothing_before_its_time(self):
        clock = SimClock()
        metro = Metronome(clock=clock)
        metro.start()
        self.assertEqual(metro.get(timeout=0.2), ("ready", 0.0, 1.0))  # at once: at start()
        self.assertIsNone(metro.get(timeout=0.2))  # beat 1 is at 1.0 s
        self.assertAlmostEqual(clock.now(), 0.2)

    def test_the_wait_between_rounds(self):
        clock = SimClock()
        metro = Metronome(clock=clock)  # beat 1 at 1.0 and 5.5 s, SHOOT at 2.5 s
        self.assertIsNone(metro.next_round())  # not started
        metro.start()
        for t, expected in [(0.0, (0.0, 1.0)), (0.7, (0.0, 1.0)), (1.2, None),  # in a round
                            (2.6, (2.5, 5.5)), (5.5, (2.5, 5.5)), (5.6, None)]:
            clock.advance_to(t)
            self.assertEqual(metro.next_round(), expected, t)

    def test_a_gap_shorter_than_two_beats_is_refused(self):
        with self.assertRaisesRegex(ValueError, "less than 2 beats"):
            Metronome(bpm=60, round_gap_s=1.8)  # READY would come before the last SHOOT


class WithoutReady:
    """The metronome's events without its READYs."""

    def __init__(self, metro):
        self.metro = metro

    def start(self):
        self.metro.start()

    def get(self, timeout):
        event = self.metro.get(timeout)
        return None if event is not None and event[0] == "ready" else event


class ThroughTheGame(unittest.TestCase):
    def test_one_round(self):
        # READY at 0, beats at 1.0, 1.5, 2.0 s, SHOOT at 2.5 s; the human pumps a fist,
        # then shows paper
        g = make_game([(0.9, "rock", 0.95), (2.53, "paper", 0.9)], [], beat_source="METRO")
        play_metronome(g, Metronome(clock=g.clock))
        self.assertIn((THROWING, RESULT), [(old, new) for _, old, new in g.game.transitions])
        self.assertEqual(len(g.log.rounds), 1)
        r = g.log.rounds[0]
        self.assertAlmostEqual(r.pred, 2.5)
        self.assertAlmostEqual(r.confirmed, 2.5)
        self.assertEqual((r.decision.move, r.outcome), ("scissors", "win"))
        self.assertEqual([c for _, c in g.hand.history if c.startswith("pump")],
                         ["pump"] * 3)  # the hand counted

    def test_ready_changes_nothing_in_the_game(self):
        def moves(wrap):
            g = make_game([(0.9, "rock", 0.95), (2.53, "paper", 0.9), (5.4, "rock", 0.95),
                           (7.03, "scissors", 0.9)], [], beat_source="METRO", cue=True)
            play_metronome(g, wrap(Metronome(clock=g.clock)), rounds=2)
            return g.hand.history, g.game.transitions

        with_ready, without = moves(lambda metro: metro), moves(WithoutReady)
        self.assertEqual(with_ready, without)  # the same moves at the same times


class PumpSpeed(unittest.TestCase):
    def test_down_for_half_a_beat_at_90_120_and_150_bpm(self):
        for bpm in (90, 120, 150):
            with self.subTest(bpm=bpm):
                args = SimpleNamespace(beats="metronome", bpm=bpm)
                g = make_game([(0.9, "rock", 0.95)], [], beat_source="METRO",
                              beat_s=main.beat_interval_s(args))  # as main.py makes the game
                play_metronome(g, Metronome(bpm=bpm, clock=g.clock))
                beat, shoot_s = 60 / bpm, g.config.fake_shoot_s
                beat_3 = max(0.1, min(beat / 2, (beat - shoot_s) / 2))  # over before the stroke
                self.assertEqual([round(down_s, 9) for _, down_s in g.hand.pumps],
                                 [round(beat / 2, 9)] * 2 + [round(beat_3, 9)])

    def test_measured_for_the_other_beat_sources(self):
        self.assertIsNone(main.beat_interval_s(SimpleNamespace(beats="imu", bpm=120)))


class GapFlag(unittest.TestCase):
    def parse(self, *argv):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(stderr):
            try:
                return main.parse_args()
            finally:
                self.stderr = stderr.getvalue()

    def test_defaults(self):
        args = self.parse("--beats", "metronome")
        self.assertEqual((args.bpm, args.round_gap_s), (120, 3.0))
        self.assertIsNone(main.make_imu(args))  # no IMU is opened

    def test_too_short_gap_is_refused(self):
        with self.assertRaises(SystemExit):
            self.parse("--beats", "metronome", "--round-gap-s", "1.0")
        self.assertIn("Use more than 1.5 s", self.stderr)  # result hold + deadline + slowest throw

    def test_a_gap_shorter_than_two_beats_is_refused(self):
        with self.assertRaises(SystemExit):
            self.parse("--beats", "metronome", "--bpm", "60", "--round-gap-s", "1.8")
        self.assertIn("READY comes 2 beats (2 s) before beat 1", self.stderr)

    def test_metronome_flags_only_with_the_metronome(self):
        with self.assertRaises(SystemExit):
            self.parse("--bpm", "100")


if __name__ == "__main__":
    unittest.main()

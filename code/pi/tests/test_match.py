"""First-to-N matches (main.py --first-to): points, the end of a match, the hand's
dismiss(), the OLED, the CSV, and a new match from the start. On a SimClock.

Each round: the human pumps a fist, shows paper just before SHOOT (the hand decides
scissors), then before the judge looks, rock (the human wins), scissors (a draw) or
still paper (the hand wins).

Run from pi/:  python -m unittest tests.test_match -v
"""

import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import main
from clock import SimClock
from config import CONFIG, Config
from control.cue import Cue, Cues
from control.fake_hand import FakeHand
from control.real_hand import DISMISS_STEP_S, DISMISS_TIMES, DISMISS_WRIST_S, READY, RealHand
from control.servo_hand import POSES, WRIST_OPEN
from control.state_machine import (ACCEPT, IDLE, MATCH_END_EXTRA_S, MATCH_END_HUMAN_S,
                                   MATCH_OVER, RESULT, WAIT_CHALLENGE, WAIT_FIST)
from tests.helpers import chant, hand_commands, make_game, play
from tests.test_servo_hand import Servos

try:
    from display.screen import GameScreen
except ImportError:  # no Pillow
    GameScreen = None

SPACING = 9.0  # seconds from one round's start to the next: room for a match's end
LATER = {"win": "paper", "lose": "rock", "draw": "scissors"}  # what the judge then sees


def quiet(message):
    pass


def match_game(outcomes, first_to, start=1.0, extra=(), **kwargs):
    """A round every SPACING s from `start`; outcomes[k]: the hand's result in round k.
    extra: more audio items. The audio ends 10 s after the last round (so the end
    of a match plays out)."""
    items, script = list(extra), []
    for k, outcome in enumerate(outcomes):
        t = start + k * SPACING
        chant_items, pred, _ = chant(start=t)
        items += chant_items
        script += [(t - 0.3, "rock", 0.95), (pred - 0.2, "paper", 0.9)]
        if LATER[outcome] != "paper":
            script.append((pred + 0.2, LATER[outcome], 0.9))
    end = start + len(outcomes) * SPACING + 10.0
    items.append((end, ("reject", end, "the test is over")))
    return make_game(script, items, first_to=first_to, **kwargs)


def entered(g, state):
    """When the game entered `state`, each time."""
    return [t for t, _, new in g.game.transitions if new == state]


def left(g, state):
    return [t for t, old, _ in g.game.transitions if old == state]


class FirstTo(unittest.TestCase):
    def test_first_to_5_ends_at_5_and_draws_do_not_count(self):
        outcomes = ["win", "draw", "win", "lose", "win", "draw", "win", "win"]
        g = match_game(outcomes, first_to=5)
        play(g)
        rounds = g.log.rounds
        self.assertEqual([r.result for r in rounds], outcomes)  # as scripted
        self.assertEqual([r.match_score for r in rounds], [""] * 7 + ["5-1"])
        self.assertEqual([r.match_winner for r in rounds], [""] * 7 + ["hand"])
        row = g.log.row(rounds[-1])
        self.assertEqual((row["match_score"], row["match_winner"]), ("5-1", "hand"))
        self.assertEqual(g.log.row(rounds[0])["match_score"], "")
        summary = [line for line in g.lines if re.search(r"\] MATCH +", line)]
        self.assertEqual(len(summary), 1)  # one line (the MATCH_OVER states aside)
        self.assertIn("the hand wins the match 5-1 (hand-human, first to 5)", summary[0])
        self.assertEqual(len(entered(g, MATCH_OVER)), 1)
        self.assertEqual([(old, new) for _, old, new in g.game.transitions[-2:]],
                         [(RESULT, MATCH_OVER), (MATCH_OVER, IDLE)])

    def test_dismiss_only_when_the_hand_wins_the_match(self):
        hand_wins = match_game(["win", "draw", "win"], first_to=2)
        human_wins = match_game(["lose", "win", "lose"], first_to=2)
        play(hand_wins)
        play(human_wins)
        commands = hand_commands(hand_wins)
        self.assertEqual(commands.count("dismiss"), 1)
        at = commands.index("dismiss")
        self.assertEqual(commands[at - 1], "ready_pose")  # as the last round ends
        self.assertEqual(hand_wins.hand.history[at][0], entered(hand_wins, MATCH_OVER)[0])
        self.assertNotIn("dismiss", hand_commands(human_wins))
        last = human_wins.log.rounds[-1]
        self.assertEqual((last.match_score, last.match_winner), ("1-2", "human"))

    def test_how_long_the_end_of_a_match_lasts(self):
        for outcomes, hold in ((["win"], CONFIG.fake_dismiss_s + MATCH_END_EXTRA_S),
                               (["lose"], MATCH_END_HUMAN_S)):
            with self.subTest(outcomes=outcomes):
                g = match_game(outcomes, first_to=1)
                play(g)
                (start,), (end,) = entered(g, MATCH_OVER), left(g, MATCH_OVER)
                self.assertAlmostEqual(end - start, hold, delta=0.021)  # a 20 ms tick
        self.assertEqual((MATCH_END_EXTRA_S, MATCH_END_HUMAN_S), (2.0, 3.0))

    def test_the_score_resets_and_a_new_match_starts(self):
        g = match_game(["win", "win", "lose", "win"], first_to=2)
        play(g)
        self.assertEqual([r.match_score for r in g.log.rounds], ["", "2-0", "", ""])
        self.assertEqual(g.game.match, {"win": 1, "lose": 1})  # the second match, 1-1
        self.assertEqual(g.game.state, IDLE)

    def test_beats_during_the_end_of_a_match_are_ignored(self):
        during, _, _ = chant(start=5.0)  # the match ends ~3.6 s; the next starts ~9.3 s
        g = match_game(["win", "win"], first_to=1, extra=during)  # two matches
        play(g)
        start, end = entered(g, MATCH_OVER)[0], left(g, MATCH_OVER)[0]
        self.assertTrue(start < 5.0 and end > 6.6, (start, end))  # the chant is inside it
        self.assertEqual(len(g.log.rounds), 2)  # the chant at 5 s didn't make a round
        self.assertFalse([t for t, _ in g.hand.pumps if start < t < end])

    def test_first_to_0_is_unchanged(self):
        outcomes = ["win", "lose", "draw", "win", "win", "lose"]
        endless, undecided = match_game(outcomes, first_to=0), match_game(outcomes, first_to=99)
        play(endless)
        play(undecided)
        self.assertEqual(endless.hand.history, undecided.hand.history)  # the same rounds
        self.assertEqual(endless.game.transitions, undecided.game.transitions)
        self.assertNotIn(MATCH_OVER, [new for _, _, new in endless.game.transitions])
        self.assertNotIn("dismiss", hand_commands(endless))
        self.assertFalse([line for line in endless.lines if "MATCH" in line])  # nor states
        self.assertEqual({endless.log.row(r)["match_score"] for r in endless.log.rounds}, {""})
        self.assertEqual(endless.game.match, {"win": 0, "lose": 0})  # nothing counted


class OneBeckon:
    """A challenge the human makes once, at once; reset() is counted."""

    def __init__(self):
        self.looks = self.resets = 0

    def update(self, now):
        self.looks += 1
        return self.looks == 1

    def reset(self):
        self.resets += 1


class BackToTheStart(unittest.TestCase):
    """The start state of each --start, with the status on the cue line again."""

    def play_one_match(self, start, chant_at, challenge=None):
        items, pred, _ = chant(start=chant_at)
        items.append((chant_at + 12, ("reject", chant_at + 12, "the test is over")))
        throw = [(0.0, "rock", 0.95), (pred - 0.2, "paper", 0.9)]
        glove = [(0.0, "rock", 0.8, 0.9), (pred - 0.2, "paper", 0.8, 0.9)]  # as the camera
        g = make_game(throw, items, glove_rows=glove, start=start, cue=True, first_to=1,
                      challenge_from=(lambda clock, glove: challenge) if challenge else None)
        play(g)
        return g

    def words(self, g):
        return [line.strip("=\a ").replace(" ", "") for _, line in g.cues]

    def test_fist(self):
        g = self.play_one_match("fist", chant_at=1.0)
        self.assertEqual(g.log.rounds[-1].match_winner, "hand")
        self.assertEqual(g.game.transitions[-1][1:], (MATCH_OVER, WAIT_FIST))
        self.assertEqual(self.words(g)[-1], "MAKEAFIST")  # the status again

    def test_duel(self):
        challenge = OneBeckon()
        g = self.play_one_match("duel", chant_at=2.5, challenge=challenge)
        self.assertEqual(len(entered(g, ACCEPT)), 1)  # the beckon at the start...
        self.assertEqual(g.game.transitions[-1][1:], (MATCH_OVER, WAIT_CHALLENGE))  # ...again
        self.assertEqual(challenge.resets, 1)
        self.assertEqual(hand_commands(g).count("beckon"), 1)
        self.assertEqual(self.words(g)[0], "CHALLENGEME")
        self.assertEqual(self.words(g)[-1], "CHALLENGEME")


class Dismiss(unittest.TestCase):
    def test_ready_then_the_wrist_alone_then_the_fingers_then_ready(self):
        servos = Servos()
        hand = RealHand(servos, settle_s=0, say=quiet)
        hand.start()
        before = len(servos.commands)
        hand.dismiss()
        self.assertEqual(servos.commands[before], ("move", READY))
        delays = servos.fire()
        self.assertEqual(len(delays), 11)  # the wrist, 9 finger steps, READY
        for got, k in zip(delays, range(11)):  # 0.4, 0.7 ... 3.4 s
            self.assertAlmostEqual(got, DISMISS_WRIST_S + k * DISMISS_STEP_S)
        steps = [targets for _, targets in servos.commands[before + 1:]]
        self.assertEqual(steps, [{"wrist": WRIST_OPEN}]  # the fingers stay closed
                         + [POSES["paper"], POSES["rock"]] * 4 + [POSES["paper"]]  # ends open
                         + [READY])  # (the wrist stays at its paper position until then)
        self.assertEqual((DISMISS_WRIST_S, DISMISS_STEP_S, DISMISS_TIMES), (0.4, 0.3, 4))
        self.assertAlmostEqual(hand.estimated_dismiss_time_s(), 3.7)

    def test_a_newer_command_cancels_the_rest(self):
        servos = Servos()
        hand = RealHand(servos, settle_s=0, say=quiet)
        hand.start()
        hand.dismiss()
        hand.ready_pose()
        self.assertEqual(servos.fire(), [])

    def test_the_fake_hand(self):
        hand = FakeHand(Config(), SimClock(), say=quiet)
        hand.start()
        hand.dismiss()
        self.assertEqual((hand.history[-1][1], hand.target), ("dismiss", "READY"))
        self.assertEqual(hand.estimated_dismiss_time_s(), 3.7)  # as RealHand's


class Cue_(unittest.TestCase):
    def test_the_cue_line_only_notes_it(self):
        printed = []
        cue = Cue(out=printed.append)
        Cues([cue]).match_over("hand", 5, 3, 3.9)
        self.assertEqual((cue.match_result, printed), (("hand", 5, 3), []))


@unittest.skipIf(GameScreen is None, "Pillow is not installed")
class TheOled(unittest.TestCase):
    def setUp(self):
        self.clock = SimClock(10.0)
        self.screen = GameScreen(None, self.clock)

    def shown(self):
        screen = self.screen.content()
        return (screen[0], screen[1], screen[3]) if screen[0] == "say" else screen

    def test_you_lose_while_the_hand_dismisses_then_0_0(self):
        self.screen.match_over("hand", 5, 1, 3.9)
        self.assertEqual(self.shown(), ("say", "YOU LOSE", "HAND 5  YOU 1"))
        self.clock.sleep(3.89)
        self.assertEqual(self.shown(), ("say", "YOU LOSE", "HAND 5  YOU 1"))
        self.clock.sleep(0.02)
        self.assertEqual(self.shown()[0::2], ("face", "HAND 0  YOU 0"))

    def test_you_win_then_rematch(self):
        self.screen.match_over("human", 2, 5, 3.0)
        self.assertEqual(self.shown(), ("say", "YOU WIN", None))
        self.clock.sleep(1.51)
        self.assertEqual(self.shown(), ("say", "...REMATCH", "HAND 2  YOU 5"))
        self.clock.sleep(1.5)
        self.assertEqual(self.shown()[0::2], ("face", "HAND 0  YOU 0"))

    def test_in_a_game(self):
        g = match_game(["win", "lose", "win"], first_to=2)
        screen = GameScreen(None, g.clock)
        g.game.cue = screen
        shown = []
        real_match_over = screen.match_over
        screen.match_over = lambda *args: (shown.append(args), real_match_over(*args))
        play(g)
        hold = CONFIG.fake_dismiss_s + MATCH_END_EXTRA_S
        self.assertEqual(shown, [("hand", 2, 1, hold)])
        self.assertEqual(screen.score, {"win": 0, "draw": 0, "lose": 0})


class TheFlag(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(io.StringIO()):
            return main.parse_args()

    def test_first_to(self):
        self.assertEqual(self.parse().first_to, 0)
        self.assertEqual(self.parse("--first-to", "5").first_to, 5)
        with self.assertRaises(SystemExit):
            self.parse("--first-to", "-1")

    def test_main_gives_it_to_the_game(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(main, "REPO", Path(folder)), \
                mock.patch.object(main, "run") as run, \
                mock.patch.object(sys, "argv", ["main.py", "--beats", "metronome",
                                                "--first-to", "5"]), \
                contextlib.redirect_stdout(out):
            main.main()
        self.assertEqual(run.call_args.args[0].first_to, 5)
        self.assertIn("first to 5", out.getvalue())


if __name__ == "__main__":
    unittest.main()

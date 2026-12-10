"""Early rock (control/decision.py HoldPolicy, with a glove): a fist still showing at
SHOOT - rock_commit_ms is committed as rock, so the hand starts paper in time; paper
or scissors held (the normal hold) by SHOOT + rock_revise_ms revises it once.

The default chant (tests/helpers.chant): SHOOT predicted at 2.5 s, confirmed at
2.58 s. The human pumps a fist (camera and glove) from 0.9 s, and opens (or not)
at the time each test sets. On a SimClock.

Run from pi/:  python -m unittest tests.test_early_rock -v
"""

import unittest

from control.state_machine import RESULT
from tests.helpers import chant, first_time, hand_commands, make_game, play

FIST = (0.9, "rock", 0.95)
GLOVE_FIST = (0.9, "rock", 0.8, 0.9)


def round_with(opens_at=None, to="paper", glove=True, then=None, **config):
    """One round: the fist opens to `to` at SHOOT + opens_at (never, if None), and
    then (a (seconds after SHOOT, gesture) pair) changes again. Returns (g, round, pred)."""
    items, pred, _ = chant()
    changes = [] if opens_at is None else [(pred + opens_at, to)]
    if then:
        changes.append((pred + then[0], then[1]))
    g = make_game([FIST] + [(t, gesture, 0.9) for t, gesture in changes], items,
                  glove_rows=([GLOVE_FIST] + [(t, gesture, 0.8, 0.9) for t, gesture in changes]
                              if glove else None), **config)
    play(g)
    return g, g.log.rounds[0], pred


class EarlyRock(unittest.TestCase):
    def test_a_fist_held_through_shoot_commits_rock_150_ms_before(self):
        g, r, pred = round_with()
        d = r.decision
        self.assertEqual((d.how, d.move), ("early rock", "paper"))
        self.assertTrue(-0.150 <= d.t - pred < -0.144, d.t - pred)  # the first 5 ms tick
        self.assertEqual(first_time(g, "throw(paper)"), d.t)  # the hand starts paper at once
        self.assertEqual((r.revised, r.move, r.outcome), ("", "paper", "win"))
        row = g.log.row(r)
        self.assertEqual((row["commit_how"], row["revised"], row["revise_ms"]),
                         ("early rock", "", ""))

    def test_opening_to_paper_50_ms_before_shoot_is_corrected_to_scissors(self):
        g, r, pred = round_with(opens_at=-0.05)
        self.assertEqual(r.decision.how, "early rock")
        self.assertEqual((r.revised, r.move, r.outcome), ("rock->paper", "scissors", "win"))
        self.assertTrue(r.revision.how.startswith("paper on 3 frames"))  # the normal hold
        commands = hand_commands(g)
        self.assertEqual([c for c in commands if c.startswith("throw")],
                         ["throw(paper)", "throw(scissors)"])  # the last command wins
        self.assertEqual(r.throw_sent, r.revision.t)
        row = g.log.row(r)
        self.assertEqual((row["revised"], row["revise_ms"]),
                         ("rock->paper", round((r.revision.t - pred) * 1000)))
        self.assertTrue(-50 < row["revise_ms"] < 120)
        self.assertTrue(any("REVISE" in line and "-> scissors instead of paper" in line
                            for line in g.lines))

    def test_opening_to_scissors_is_corrected_to_rock(self):
        _, r, _ = round_with(opens_at=-0.05, to="scissors")
        self.assertEqual((r.revised, r.move), ("rock->scissors", "rock"))

    def test_an_opening_after_shoot_plus_120_ms_is_not_corrected(self):
        g, r, _ = round_with(opens_at=0.13)
        self.assertEqual((r.revised, r.move, r.outcome), ("", "paper", "draw"))
        self.assertEqual([c for c in hand_commands(g) if c.startswith("throw")], ["throw(paper)"])

    def test_a_correction_while_the_result_shows(self):
        g, r, pred = round_with(opens_at=0.06)  # SHOOT confirmed at +80 ms: RESULT
        result_at = next(t for t, _, new in g.game.transitions if new == RESULT)
        self.assertLess(result_at, r.revision.t)
        self.assertLessEqual(r.revision.t, pred + 0.12)
        self.assertEqual((r.move, r.outcome), ("scissors", "win"))  # judged on the counter
        ready_at = [t for t, c in g.hand.history if c == "ready_pose"][-1]
        self.assertAlmostEqual(ready_at, r.est_finish + g.config.result_hold_ms / 1000,
                               delta=0.006)  # held for the new throw

    def test_at_most_one_correction(self):
        g, r, _ = round_with(opens_at=-0.05, then=(0.03, "scissors"))
        self.assertEqual(r.revised, "rock->paper")
        self.assertEqual([c for c in hand_commands(g) if c.startswith("throw")],
                         ["throw(paper)", "throw(scissors)"])


class Unchanged(unittest.TestCase):
    """Paper and scissors shown early, and rounds without a glove, are as before."""

    def same_as_without(self, **kwargs):
        g, r, _ = round_with(**kwargs)
        old, old_r, _ = round_with(rock_commit_ms=None, **kwargs)
        self.assertEqual(g.hand.history, old.hand.history)  # same moves, same times
        self.assertEqual((r.decision.how, r.decision.t, r.revised),
                         (old_r.decision.how, old_r.decision.t, ""))
        return r

    def test_paper_and_scissors_rounds(self):
        for to in ("paper", "scissors"):
            with self.subTest(to=to):
                r = self.same_as_without(opens_at=-0.35, to=to)
                self.assertTrue(r.decision.how.startswith(f"{to} on "), r.decision.how)

    def test_without_a_glove(self):
        r = self.same_as_without(glove=False)
        self.assertNotEqual(r.decision.how, "early rock")


if __name__ == "__main__":
    unittest.main()

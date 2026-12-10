"""The game's state machine, driven by scripted audio events and scripted vision.

The default chant (tests/helpers.chant): beats at 1.0, 1.5, 2.0 s, SHOOT
predicted at 2.5 s (its "sh" at 2.35 s), confirmed at 2.58 s. The scripted human
pumps a fist (seen as rock) from 0.9 s and forms their throw around SHOOT.
FakeHand throw times (the fingers): rock 0.20 s, paper 0.25 s, scissors 0.30 s.
The hand pumps on beats 1-3; its elbow's shoot stroke (0.30 s) starts at 2.2 s,
timed from the beats, and lands at SHOOT whatever the decision.
"""

import unittest

from config import GESTURES
from control.real_hand import RealHand
from control.state_machine import ARMED, IDLE, LISTENING, RESULT, THROWING
from control.metronome import Metronome
from tests.helpers import chant, first_time, hand_commands, make_game, play, play_metronome

FIST = (0.9, "rock", 0.95)  # the pumping fist, from just before beat 1


def states(g):
    return [(old, new) for _, old, new in g.game.transitions]


class NormalRound(unittest.TestCase):
    def setUp(self):
        items, self.pred, self.confirmed = chant()
        self.g = make_game([FIST, (self.pred + 0.03, "paper", 0.9)], items)
        play(self.g)
        self.r = self.g.log.rounds[0]

    def test_goes_through_every_state(self):
        self.assertEqual(states(self.g), [(IDLE, LISTENING), (LISTENING, ARMED),
                                          (ARMED, THROWING), (THROWING, RESULT), (RESULT, IDLE)])

    def test_hand_pumps_then_throws_the_winning_move(self):
        self.assertEqual(hand_commands(self.g),
                         ["start", "ready_pose", "pump", "pump", "pump", "shoot",
                          "throw(scissors)", "ready_pose", "safe_stop", "release"])
        self.assertEqual(self.r.outcome, "win")

    def test_commits_once_the_throw_is_held(self):
        d = self.r.decision
        self.assertEqual(d.how, "paper on 3 frames in a row (25 ms at 120 fps)")
        self.assertGreater(d.t, self.pred + 0.03)        # not before the paper existed
        self.assertLess(d.t, self.pred + 0.08)           # 25 ms of frames + latency
        self.assertEqual(first_time(self.g, "throw(scissors)"), d.t)  # thrown at once

    def test_timing_log_row(self):
        r, vowel, sh = self.r, self.pred, self.pred - 0.15
        row = self.g.log.row(r)
        self.assertEqual(len(self.g.log.rounds), 1)
        self.assertEqual(row["move"], "scissors")
        self.assertEqual(row["readable_gesture"], "paper")
        self.assertEqual(row["readable_after_vowel_ms"], round((r.first_readable - vowel) * 1000))
        self.assertEqual(row["finish_after_sh_ms"], round((r.est_finish - sh) * 1000))
        self.assertEqual(row["finish_after_vowel_ms"], round((r.est_finish - vowel) * 1000))
        self.assertEqual(row["confirmed_s"], round(self.confirmed, 3))
        self.assertEqual(row["vision_fps"], 120.0)       # measured from the fake's frames
        self.assertEqual(row["fallback"], "")


class ThePumpingFist(unittest.TestCase):
    """A fist before SHOOT is the pump, not a throw: it must not trigger 'paper'."""

    def test_pumping_fist_does_not_cause_an_early_paper(self):
        items, pred, _ = chant()
        g = make_game([FIST, (pred + 0.03, "scissors", 0.9)], items)
        play(g)
        r = g.log.rounds[0]
        self.assertNotIn("throw(paper)", hand_commands(g))
        self.assertEqual(r.decision.move, "rock")        # it waited for the real throw
        self.assertGreater(r.decision.t, pred + 0.03)
        self.assertEqual(r.outcome, "win")

    def test_fist_counts_as_rock_only_after_shoot(self):
        items, pred, confirmed = chant()
        g = make_game([FIST], items)                     # the fist stays: they throw rock
        play(g)
        r = g.log.rounds[0]
        self.assertEqual(r.decision.move, "paper")
        self.assertEqual(r.decision.how, "rock on 12 frames in a row (100 ms at 120 fps)")
        self.assertGreaterEqual(r.first_readable, confirmed)
        self.assertGreaterEqual(first_time(g, "throw(paper)"), confirmed + 11 / 120)

    def test_fist_still_closed_just_after_shoot_is_not_rock_yet(self):
        """Every throw starts as a fist: a slow paper, ~90 ms after SHOOT, still wins."""
        items, pred, confirmed = chant()
        g = make_game([FIST, (confirmed + 0.09, "paper", 0.9)], items)
        play(g)
        self.assertEqual(g.log.rounds[0].decision.move, "scissors")

    def test_fixed_policy_reads_the_pump_and_loses(self):
        """The first design, for comparison: at pred - 300 ms it only sees the fist."""
        items, pred, _ = chant()
        g = make_game([FIST, (pred + 0.03, "scissors", 0.9)], items, policy="fixed")
        play(g)
        r = g.log.rounds[0]
        self.assertEqual(r.decision.move, "paper")
        self.assertAlmostEqual(r.decision.t, pred - 0.30, delta=0.006)
        self.assertEqual(r.outcome, "lose")


class Timing(unittest.TestCase):
    def test_early_throw_waits_so_the_hand_lands_at_shoot(self):
        items, pred, _ = chant()
        g = make_game([FIST, (pred - 0.35, "paper", 0.9)], items)  # shows paper early
        play(g)
        r = g.log.rounds[0]
        self.assertLess(r.decision.t, pred - 0.30)
        self.assertAlmostEqual(r.throw_sent, pred - 0.30, delta=0.006)  # 0.30 s move
        self.assertAlmostEqual(r.est_finish, pred, delta=0.05)  # lands within 50 ms of SHOOT

    def test_the_real_hands_throw_times_land_at_shoot_too(self):
        # RealHand's throws include the elbow's swing up from beat 3's held-down pump
        for shown, thrown in [("paper", "scissors"), ("scissors", "rock")]:
            with self.subTest(shown=shown):
                items, pred, _ = chant()
                g = make_game([FIST, (pred - 0.35, shown, 0.9)], items)
                g.hand.estimated_move_time_s = RealHand().estimated_move_time_s
                play(g)
                r = g.log.rounds[0]
                self.assertEqual(r.decision.move, thrown)
                move_s = RealHand().estimated_move_time_s(thrown)
                self.assertAlmostEqual(r.throw_sent, pred - move_s, delta=0.006)
                self.assertAlmostEqual(r.est_finish, pred, delta=0.05)

    def test_late_thrower_is_committed_at_the_deadline(self):
        items, pred, _ = chant()
        blurred = (pred, "none", 0.6)                    # mid-throw the model can't tell
        g = make_game([FIST, blurred, (pred + 0.18, "paper", 0.9)], items)  # 20 ms before
        play(g)
        r = g.log.rounds[0]
        self.assertEqual(r.decision.how, "deadline: paper")
        self.assertEqual(r.decision.move, "scissors")
        self.assertAlmostEqual(r.decision.t, pred + 0.20, delta=0.006)


class VisionFallbacks(unittest.TestCase):
    """Unusable readings at the deadline: the random fallback move, and why."""

    def check_fallback(self, script, reason_start):
        items, pred, _ = chant()
        g = make_game(script, items)
        play(g)
        d = g.log.rounds[0].decision
        self.assertEqual(d.how, "deadline: fallback")
        self.assertTrue(d.fallback.startswith(reason_start), d.fallback)
        self.assertIn(d.move, GESTURES)
        self.assertAlmostEqual(d.t, pred + 0.20, delta=0.006)
        return g

    def test_stale_vision(self):
        g = self.check_fallback([FIST, (2.30, "freeze", 0.9)], "stale")
        self.assertIn("unclear (stale", g.log.rounds[0].human_throw)

    def test_low_confidence(self):
        self.check_fallback([FIST, (2.53, "scissors", 0.45)], "low confidence (0.45)")

    def test_none_gesture(self):
        self.check_fallback([FIST, (2.53, "none", 0.95)], "no gesture seen")


class Aborts(unittest.TestCase):
    def test_no_shoot(self):
        items, _, _ = chant(fourth=None)
        g = make_game([FIST], items)
        play(g)
        r = g.log.rounds[0]
        self.assertEqual(r.outcome, "no_shoot")
        self.assertEqual(states(g)[-1], (THROWING, IDLE))  # thrown at the deadline, then aborted
        self.assertEqual(hand_commands(g)[-3:], ["ready_pose", "safe_stop", "release"])

    def test_wrong_fourth_word(self):
        items, pred, _ = chant(fourth="paper")
        g = make_game([FIST, (pred + 0.03, "paper", 0.9)], items)
        play(g)
        r = g.log.rounds[0]
        self.assertEqual(r.outcome, "wrong_word")
        self.assertEqual(states(g)[-1][1], IDLE)
        self.assertEqual(hand_commands(g)[-3:], ["ready_pose", "safe_stop", "release"])

    def test_chant_restarted(self):
        items, pred, _ = chant(fourth=None)
        items.append((pred + 0.19, ("beat", pred + 0.10, 1, None)))  # a new beat 1
        g = make_game([FIST], items)
        play(g)
        self.assertEqual(g.log.rounds[0].outcome, "chant_restarted")
        self.assertIsNone(g.log.rounds[0].decision)                  # before the deadline
        self.assertEqual(states(g)[-2:], [(ARMED, IDLE), (IDLE, LISTENING)])

    def test_chant_stops_before_beat_3(self):
        items, _, _ = chant(fourth=None)
        quiet = (4.0, ("reject", 3.9, "not a beat: too short (30 ms)"))  # keeps it running
        g = make_game([FIST], items[:2] + [quiet])                   # beats 1 and 2 only
        play(g)
        self.assertEqual(states(g), [(IDLE, LISTENING), (LISTENING, IDLE)])
        self.assertEqual(g.log.rounds, [])


class StrayTriggers(unittest.TestCase):
    def test_shoot_without_beats_is_ignored(self):
        g = make_game([FIST], [(1.0, ("shoot", 0.85, 1.0))])
        play(g)
        self.assertEqual(g.log.rounds, [])
        self.assertFalse(any(c.startswith("throw") for c in hand_commands(g)))
        self.assertTrue(any("IGNORE" in line and "before beat 3" in line for line in g.lines))

    def test_double_trigger_is_ignored(self):
        items, _, confirmed = chant()
        items.append((confirmed + 0.10, ("shoot", confirmed - 0.05, confirmed + 0.10)))
        g = make_game([FIST, (2.53, "paper", 0.9)], items)
        play(g)
        self.assertEqual(len(g.log.rounds), 1)
        self.assertEqual(sum(c.startswith("throw") for c in hand_commands(g)), 1)
        self.assertTrue(any("double trigger" in line for line in g.lines))


class Safety(unittest.TestCase):
    def test_ctrl_c_mid_throw(self):
        items, pred, _ = chant()
        items.append((pred + 0.15, KeyboardInterrupt()))
        g = make_game([FIST, (pred + 0.03, "paper", 0.9)], items)
        play(g)                                                      # must not raise
        thrown = first_time(g, "throw(scissors)")
        self.assertTrue(thrown < pred + 0.15 < thrown + 0.30)        # Ctrl+C came mid-throw
        self.assertEqual(hand_commands(g)[-2:], ["safe_stop", "release"])
        self.assertFalse(g.hand.is_moving())
        self.assertEqual(g.hand.target, "REST")
        self.assertEqual(g.log.rounds[0].outcome, "interrupted")

    def test_error_still_stops_the_hand_safely(self):
        items, _, _ = chant()
        g = make_game([FIST], items)

        def broken_camera():
            raise RuntimeError("camera unplugged")
        g.vision.latest = broken_camera
        with self.assertRaises(RuntimeError):
            play(g)
        self.assertEqual(hand_commands(g)[-2:], ["safe_stop", "release"])
        self.assertFalse(g.hand.is_moving())
        self.assertEqual(g.log.rounds[0].note, "error: RuntimeError")


class IdlePose(unittest.TestCase):
    def test_rest_between_rounds(self):
        items, pred, _ = chant()
        g = make_game([FIST, (pred + 0.03, "paper", 0.9)], items, idle_pose="rest")
        play(g)
        self.assertEqual(hand_commands(g),
                         ["start", "ready_pose", "pump", "pump", "shoot", "throw(scissors)",
                          "reset", "safe_stop", "release"])


class PumpSpeed(unittest.TestCase):
    """The pumps go down for half a beat, measured from one beat to the next."""

    def test_half_the_time_between_the_last_two_beats(self):
        items, _, _ = chant(gap=0.5)
        later, _, _ = chant(start=5.0, gap=0.4)  # a second round, faster
        g = make_game([FIST], items + later)
        play(g)
        self.assertEqual([None if d is None else round(d, 9) for _, d in g.hand.pumps],
                         [None, 0.25, 0.1,    # beat 1: nothing measured yet; beat 3: over
                          0.25, 0.2, 0.1])    # before the stroke; beat 1 keeps the last tempo

    def test_never_less_than_0_1_s(self):
        items, _, _ = chant(gap=0.15)
        g = make_game([FIST], items)
        play(g)
        self.assertEqual([d for _, d in g.hand.pumps], [None, 0.1, 0.1])


class ShootStroke(unittest.TestCase):
    """The elbow's stroke is timed from the beats; the decision only sets the fingers."""

    def round_with(self, script):
        items, pred, _ = chant()
        g = make_game(script, items)
        play(g)
        return g, g.log.rounds[0], pred

    def test_the_elbow_does_not_wait_for_the_decision(self):
        _, pred, _ = chant()
        scripts = {"early": [FIST, (pred - 0.35, "paper", 0.9)],
                   "normal": [FIST, (pred + 0.03, "paper", 0.9)],
                   "late": [FIST, (pred, "none", 0.6), (pred + 0.18, "paper", 0.9)]}
        starts, decided = set(), []
        for name, script in scripts.items():
            g, r, pred = self.round_with(script)
            starts.add(first_time(g, "shoot"))
            decided.append(r.decision.t)
        self.assertEqual(len(starts), 1)  # the same moment, decided 0.5 s apart or not
        self.assertGreater(max(decided) - min(decided), 0.5)
        shoot_s = g.config.fake_shoot_s
        self.assertTrue(pred - shoot_s <= starts.pop() < pred - shoot_s + 0.006)  # lands at SHOOT

    def test_an_early_decision_lands_the_fingers_with_the_elbow(self):
        _, r, pred = self.round_with([FIST, (pred_of_chant() - 0.35, "paper", 0.9)])
        self.assertAlmostEqual(r.elbow_land, pred, delta=0.006)
        self.assertAlmostEqual(r.est_finish, r.elbow_land, delta=0.006)

    def test_a_late_decision_moves_the_fingers_at_once(self):
        p = pred_of_chant()
        _, r, _ = self.round_with([FIST, (p, "none", 0.6), (p + 0.18, "paper", 0.9)])
        self.assertGreater(r.decision.t, r.elbow_land)  # after the elbow landed
        self.assertEqual(r.throw_sent, r.decision.t)    # no waiting

    def test_the_throw_is_held_at_the_shoot_end_for_the_result(self):
        g, r, _ = self.round_with([FIST, (pred_of_chant() + 0.03, "paper", 0.9)])
        commands = hand_commands(g)
        shoot = commands.index("shoot")
        self.assertEqual(commands[shoot + 1:shoot + 3], ["throw(scissors)", "ready_pose"])
        result_at = next(t for t, _, new in g.game.transitions if new == RESULT)
        ready_at = [t for t, c in g.hand.history if c == "ready_pose"][-1]
        self.assertAlmostEqual(ready_at - max(result_at, r.est_finish),
                               g.config.result_hold_ms / 1000, delta=0.006)

    def test_beat_3s_pump_is_over_when_the_stroke_starts(self):
        g = make_game([(0.9, "rock", 0.95)], [], beat_source="METRO", beat_s=60 / 90)
        play_metronome(g, Metronome(bpm=90, clock=g.clock))
        pump_t, down_s = g.hand.pumps[2]
        self.assertAlmostEqual(pump_t + 2 * down_s, first_time(g, "shoot"), delta=0.006)

    def test_an_aborted_round_ends_at_the_top(self):
        items, pred, _ = chant(fourth=None)
        items.append((pred + 0.19, ("beat", pred + 0.10, 1, None)))  # the chant starts again
        g = make_game([FIST], items)
        play(g)
        commands = hand_commands(g)
        self.assertEqual(g.log.rounds[0].outcome, "chant_restarted")  # no throw came
        self.assertEqual(commands[commands.index("shoot") + 1], "ready_pose")  # back to the top


class TimingLine(unittest.TestCase):
    """Each round's chain, in ms from the predicted SHOOT: a summary line and CSV columns."""

    def test_the_line_and_the_columns(self):
        items, pred, _ = chant()
        g = make_game([FIST, (pred + 0.03, "paper", 0.9)], items,
                      glove_rows=[(0.9, "rock", 0.8, 0.9), (pred - 0.1, "paper", 0.8, 0.9)])
        play(g)
        r = g.log.rounds[0]
        row = g.log.row(r)
        for name, t in [("glove_first_read", r.glove_first), ("decision", r.decision.t),
                        ("elbow_start", r.elbow_start), ("elbow_land", r.elbow_land),
                        ("fingers_start", r.throw_sent), ("fingers_land", r.est_finish)]:
            self.assertEqual(row[f"{name}_ms"], round((t - pred) * 1000), name)
        self.assertAlmostEqual(r.glove_first, pred - 0.1, delta=0.006)  # paper on the glove
        self.assertTrue(0 <= row["elbow_land_ms"] <= 5)  # on the first 5 ms tick at its time
        line = next(line for line in g.lines if line.startswith("  timing  vs SHOOT: "))
        self.assertIn(f"glove first read {row['glove_first_read_ms']:+d} ms | decision ", line)
        self.assertIn(f"| fingers land {row['fingers_land_ms']:+d} ms", line)

    def test_without_a_glove(self):
        items, pred, _ = chant()
        g = make_game([FIST, (pred + 0.03, "paper", 0.9)], items)
        play(g)
        self.assertEqual(g.log.row(g.log.rounds[0])["glove_first_read_ms"], "")
        self.assertTrue(any("glove first read - | decision" in line for line in g.lines))


def pred_of_chant():
    return chant()[1]


if __name__ == "__main__":
    unittest.main()

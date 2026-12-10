"""main.py --start duel / fist: palm up and the beckon (glove/beckon.py), the hand's
beckon (real_hand.py), the states before the count, IMU beats ignored until the
fist, the hand's pumps following the human's tempo, the per-round pump columns,
--start now unchanged, and tools/calibrate_palm.py. Simulated glove and IMU on a
SimClock; no real timers.

Run from pi/:  python -m unittest tests.test_duel -v
"""

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import main
from clock import SimClock
from control.real_hand import (BECKON_CURL, BECKON_STEP_S, BECKON_TIMES, PUMP_TOP, READY,
                               RealHand)
from control.servo_hand import FINGERS as HAND_FINGERS
from control.servo_hand import ServoHand, load_calibration
from control.state_machine import (ACCEPT, ARMED, COUNTING, FIST_HOLD_S, IDLE, LISTENING,
                                   RESULT, THROWING, WAIT_CHALLENGE, WAIT_FIST)
from glove.beckon import Beckon, Challenge, PalmUp
from glove.flex import load_calibration as load_glove_calibration
from glove.flex import make_calibration, save_calibration
from glove.mpu6500 import FakeMPU6500, ImuSample
from tests.helpers import BEAT_DELAY, ScriptedGlove, chant, make_game, play
from tests.test_servo_hand import CAL, Recorder, Servos

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import calibrate_palm  # noqa: E402

UP = (0.0, 0.0, -1.0)   # the calibrated palm-up vector: chip down
DOWN = (0.0, 0.0, 1.0)
OPEN, BENT = (0.1, 0.1), (0.9, 0.9)  # (index, ring) bends
FIST = (0.9, "rock", 0.95)


def tilted(deg):
    """An accel vector deg degrees away from UP."""
    r = math.radians(deg)
    return (math.sin(r), 0.0, -math.cos(r))


def quiet(message):
    pass


class SimImu:
    """Stands in for ImuBeats.latest(): rows of (time_s, accel), the newest that has started."""

    def __init__(self, clock, rows):
        self.clock, self.rows = clock, rows

    def latest(self):
        now = self.clock.now()
        rows = [row for row in self.rows if row[0] <= now]
        return ImuSample(round(now * 1e9), rows[-1][1], (0.0, 0.0, 0.0), 25.0) if rows else None


# --- Palm up and the beckon ---------------------------------------------------------------

class PalmUpDetection(unittest.TestCase):
    def test_held_0_3_s(self):
        p = PalmUp(UP)
        self.assertEqual([p.update(t, tilted(10)) for t in (0.0, 0.29, 0.3)], [False, False, True])

    def test_within_35_degrees(self):
        for deg, up in ((34, True), (36, False)):
            p = PalmUp(UP)
            self.assertEqual(p.update(0.0, tilted(deg)) or p.update(0.5, tilted(deg)), up, deg)

    def test_turning_away_starts_the_hold_again(self):
        p = PalmUp(UP)
        p.update(0.0, UP)
        p.update(0.2, DOWN)
        self.assertFalse(p.update(0.25, UP))
        self.assertFalse(p.update(0.5, UP))
        self.assertTrue(p.update(0.55, UP))


TWO_CURLS = [(0.0, OPEN), (0.3, BENT), (0.6, OPEN), (0.9, BENT), (1.2, OPEN)]


def beckons(steps, palm_up=True):
    """The times Beckon reports a beckon, fed (t, bends) steps."""
    b = Beckon()
    return [t for t, bends in steps if b.update(t, palm_up, bends)]


class BeckonDetection(unittest.TestCase):
    def test_two_curls_within_2_5_s(self):
        self.assertEqual(beckons(TWO_CURLS), [1.2])

    def test_a_single_curl_does_not_count(self):
        self.assertEqual(beckons(TWO_CURLS[:3]), [])

    def test_palm_down_does_not_count(self):
        self.assertEqual(beckons(TWO_CURLS, palm_up=False), [])

    def test_too_slow(self):
        self.assertEqual(beckons([(0.0, OPEN), (0.3, BENT), (0.6, OPEN), (2.9, BENT),
                                  (3.2, OPEN)]), [])  # 2.9 s from the first curl's start

    def test_hysteresis_one_curl_counts_once(self):
        jitter = [(0.0, OPEN), (0.3, BENT), (0.35, (0.55, 0.55)), (0.4, BENT),
                  (0.45, (0.4, 0.4)), (0.5, BENT), (0.6, OPEN)]  # bent until both < 0.3
        self.assertEqual(beckons(jitter), [])  # still one curl
        self.assertEqual(beckons(jitter + [(0.9, BENT), (1.2, OPEN)]), [1.2])

    def test_both_fingers(self):
        self.assertEqual(beckons([(t, (0.9, 0.1) if b == BENT else b) for t, b in TWO_CURLS]), [])

    def test_no_double_counting_after_a_beckon(self):
        four = TWO_CURLS + [(1.5, BENT), (1.8, OPEN), (2.1, BENT), (2.4, OPEN)]
        self.assertEqual(beckons(four), [1.2, 2.4])  # not at the third curl


class ChallengeDetection(unittest.TestCase):
    def watch(self, accel):
        clock = SimClock()
        glove = ScriptedGlove(clock, [(t, "paper", 0.8, 0.9, b) for t, b in TWO_CURLS])
        challenge = Challenge(SimImu(clock, [(0.0, accel)]), glove, UP)
        seen = []
        for k in range(100):  # 2 s, every 20 ms, as the game ticks
            clock.advance_to(k * 0.02)
            if challenge.update(clock.now()):
                seen.append(round(clock.now(), 2))
        return seen

    def test_palm_up_beckon(self):
        self.assertEqual(self.watch(UP), [1.2])

    def test_palm_down_beckon(self):
        self.assertEqual(self.watch(DOWN), [])


# --- The hand ---------------------------------------------------------------------------------

class HandBeckon(unittest.TestCase):
    def test_palm_up_index_and_middle_curl_three_times_then_ready(self):
        servos = Servos()
        hand = RealHand(servos, settle_s=0, say=quiet)
        hand.start()
        before = len(servos.commands)
        hand.beckon()
        self.assertEqual(servos.commands[before],
                         ("move", {"wrist": "palm_up", "elbow": PUMP_TOP, "thumb": 0.0,
                                   "index": 0.0, "middle": 0.0, "ring": 1.0, "pinky": 1.0}))
        self.assertEqual(BECKON_TIMES, 3)
        self.assertEqual(servos.fire(), [BECKON_STEP_S * k for k in range(1, 8)])
        steps = [targets for _, targets in servos.commands[before + 1:]]
        self.assertEqual(steps[:6], [{"index": c, "middle": c}  # thumb, ring, pinky stay put
                                     for c in (BECKON_CURL, 0.0) * 3])
        self.assertEqual(steps[6], READY)
        self.assertEqual(hand.estimated_beckon_time_s(), 8 * BECKON_STEP_S)

    def test_a_newer_command_cancels_the_rest(self):
        servos = Servos()
        hand = RealHand(servos, settle_s=0, say=quiet)
        hand.start()
        hand.beckon()
        hand.ready_pose()
        self.assertEqual(servos.fire(), [])

    def test_palm_up_is_a_pulse_from_calibration(self):
        rec = Recorder()
        servos = ServoHand(CAL, say=quiet, driver=rec)
        servos.move({"wrist": "palm_up"})
        self.assertEqual(rec.last(CAL["wrist"]["channel"]), CAL["wrist"]["palm_up_us"])
        with self.assertRaisesRegex(ValueError, "no palm_down_us"):
            servos.move({"wrist": "palm_down"})

    def test_the_calibration_file(self):
        cal = load_calibration()
        self.assertEqual((cal["thumb"]["channel"], cal["wrist"]["palm_up_us"]), (9, 2920))


# --- The game ----------------------------------------------------------------------------------

def duel_game(items, glove_rows, imu_rows, script, start="duel"):
    restarts = []
    g = make_game(script, items, glove_rows=glove_rows, start=start, cue=True,
                  beat_source="IMU", restart_beats=lambda: restarts.append(g.clock.now()),
                  challenge_from=lambda clock, glove: Challenge(SimImu(clock, imu_rows),
                                                                glove, UP))
    g.restarts = restarts
    return g


class Duel(unittest.TestCase):
    """Beckon at 1.4 s, the hand's beckon (1.8 s), a fist from 3.5 s, the count from
    4.5 s (SHOOT at 6.0 s). Beats at 2.0 and 2.5 s (before the fist) and one
    stamped 3.7 s that arrives after it are ignored."""

    def setUp(self):
        curls = [(t, "rock" if b == BENT else "paper", 0.8, 0.9, b) for t, b in TWO_CURLS]
        glove_rows = ([(t + 0.2, s, sc, c, b) for t, s, sc, c, b in curls]  # beckon by 1.4 s
                      + [(3.5, "rock", 0.8, 0.9, BENT), (6.03, "paper", 0.8, 0.9, OPEN)])
        early = [(2.0 + BEAT_DELAY, ("beat", 2.0, 1, None)),
                 (2.5 + BEAT_DELAY, ("beat", 2.5, 2, None)),
                 (3.85, ("beat", 3.7, 1, None))]  # from just before the fist
        items, self.pred, _ = chant(start=4.5)
        self.g = duel_game(early + items, glove_rows, [(0.0, UP), (1.6, DOWN)],
                           [FIST, (self.pred + 0.03, "paper", 0.9)])
        play(self.g)

    def test_the_states_in_order(self):
        self.assertEqual([(old, new) for _, old, new in self.g.game.transitions],
                         [(WAIT_CHALLENGE, ACCEPT), (ACCEPT, WAIT_FIST), (WAIT_FIST, COUNTING),
                          (COUNTING, LISTENING), (LISTENING, ARMED), (ARMED, THROWING),
                          (THROWING, RESULT), (RESULT, WAIT_FIST)])
        times = {}
        for t, _, new in self.g.game.transitions:
            times.setdefault(new, t)  # the first time each state was entered
        self.assertAlmostEqual(times[ACCEPT], 1.4, delta=0.021)  # the beckon, at a 20 ms tick
        self.assertAlmostEqual(times[WAIT_FIST] - times[ACCEPT], 1.8, delta=0.021)
        self.assertAlmostEqual(times[COUNTING], 3.5 + FIST_HOLD_S, delta=0.021)

    def test_the_hand_beckons_then_pumps_only_after_the_fist(self):
        commands = [c for _, c in self.g.hand.history]
        self.assertEqual(commands[:3], ["start", "ready_pose", "beckon"])
        self.assertEqual([round(t - BEAT_DELAY, 2) for t, _ in self.g.hand.pumps], [4.5, 5.0, 5.5])
        self.assertEqual(self.g.restarts, [self.g.game.transitions[2][0]])  # at the fist

    def test_the_status_then_the_count(self):
        words = [line.strip("=\a ").replace(" ", "") for _, line in self.g.cues]
        self.assertEqual(words[:7], ["CHALLENGEME", "CHALLENGEACCEPTED", "MAKEAFIST",
                                     "ROCK", "PAPER", "SCISSORS", "SHOOT!"])
        self.assertEqual(words[-1], "MAKEAFIST")  # after the round, the next fist
        self.assertEqual(self.g.game.cue.current(), "Make a fist")  # on the window too


class Fist(unittest.TestCase):
    def test_imu_beats_before_the_fist_are_ignored(self):
        early = [(t + BEAT_DELAY, ("beat", t, n, None)) for n, t in ((1, 0.5), (2, 1.0))]
        early.append((2.35, ("beat", 2.25, 1, None)))  # stamped before the fist at 2.3 s
        items, pred, _ = chant(start=3.0)
        g = duel_game(early + items, [(0.0, "paper", 0.8, 0.9), (2.0, "rock", 0.8, 0.9)],
                      [], [FIST, (pred + 0.03, "paper", 0.9)], start="fist")
        play(g)
        self.assertEqual(g.game.transitions[0][1:], (WAIT_FIST, COUNTING))
        self.assertEqual([round(t - BEAT_DELAY, 2) for t, _ in g.hand.pumps], [3.0, 3.5, 4.0])
        self.assertEqual(len(g.log.rounds), 1)

    def pumps_at(self, gap):
        items, pred, _ = chant(start=3.0, gap=gap)
        g = duel_game(items, [(0.0, "paper", 0.8, 0.9), (2.0, "rock", 0.8, 0.9)], [],
                      [FIST, (pred + 0.03, "paper", 0.9)], start="fist")
        play(g)
        return g, g.log.rounds[0], pred

    def test_pumps_follow_a_slow_and_a_fast_tempo(self):
        for gap in (0.7, 0.4):  # 86 and 150 bpm
            with self.subTest(gap=gap):
                g, r, pred = self.pumps_at(gap)
                times = [t for t, _ in g.hand.pumps]
                self.assertEqual([round(t - BEAT_DELAY, 3) for t in times],
                                 [3.0, round(3.0 + gap, 3), round(3.0 + 2 * gap, 3)])
                down = [d for _, d in g.hand.pumps]
                self.assertIsNone(down[0])                    # beat 1: no tempo yet
                self.assertAlmostEqual(down[1], gap / 2)      # half the measured gap
                self.assertLessEqual(down[2], gap / 2 + 1e-9)  # beat 3: over before the stroke
                self.assertTrue(0 <= r.elbow_land - pred <= 0.006)  # still lands at SHOOT
                row = g.log.row(r)
                self.assertEqual((row["human_tempo_ms"], row["pump_lag_ms"]),
                                 (round(gap * 1000), round(BEAT_DELAY * 1000)))
                self.assertTrue(any(line.startswith("  pumps   human tempo ") for line in g.lines))

    def test_too_fast_to_land_on_time(self):
        # 0.3 s between pumps: beat 3 is heard 0.21 s before SHOOT, the stroke takes 0.3 s
        g, r, pred = self.pumps_at(0.3)
        heard_3 = 3.6 + BEAT_DELAY
        self.assertAlmostEqual(r.elbow_start, heard_3, delta=0.006)  # at once
        self.assertAlmostEqual(r.elbow_land, heard_3 + g.config.fake_shoot_s, delta=0.006)


class StartNow(unittest.TestCase):
    def test_unchanged(self):
        items, pred, _ = chant()
        g = make_game([FIST, (pred + 0.03, "paper", 0.9)], items)
        play(g)
        self.assertEqual(g.game.transitions[0][1:], (IDLE, LISTENING))
        self.assertEqual(g.game.transitions[-1][2], IDLE)
        self.assertFalse({WAIT_CHALLENGE, ACCEPT, WAIT_FIST, COUNTING}
                         & {new for _, _, new in g.game.transitions})


class StartFlag(unittest.TestCase):
    def parse(self, *argv):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(stderr):
            try:
                return main.parse_args()
            except SystemExit:
                raise SystemExit(stderr.getvalue())

    def test_now_by_default(self):
        args = self.parse()
        self.assertEqual((args.start, args.cue), ("now", "off"))

    def test_duel_and_fist_need_the_live_glove(self):
        for start in ("duel", "fist"):
            with self.subTest(start=start), self.assertRaisesRegex(SystemExit, "--glove live"):
                self.parse("--start", start, "--glove", "fake")
        args = self.parse("--start", "duel", "--glove", "live", "--glove-pid", "g01",
                          "--beats", "imu")
        self.assertEqual(args.cue, "on")  # the statuses show on the cue line

    def run_main(self, beats, palm_up=UP):
        """main.main() for --start duel, with a pretend glove and IMU and run() stubbed
        out. Returns run()'s arguments."""
        class Glove:  # glove.flex.Glove's part that main.py uses
            cal = SimpleNamespace(pid="g01", palm_up=palm_up)

            def latest(self):
                return None

        argv = ["main.py", "--start", "duel", "--glove", "live", "--glove-pid", "g01",
                "--beats", beats, "--quiet"]
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(main, "REPO", Path(folder)), \
                mock.patch.object(main, "make_glove", return_value=Glove()), \
                mock.patch.object(main, "make_imu", return_value=FakeMPU6500()), \
                mock.patch.object(main, "run") as run, \
                mock.patch.object(sys, "argv", argv):
            main.main()
            run.call_args.args[0].log.close()  # run() would have, in stop_safely()
        return run.call_args

    def test_main_wires_the_duel(self):
        for beats, separate in (("imu-fake", False), ("metronome", True)):
            with self.subTest(beats=beats):
                call = self.run_main(beats)
                game, source, parts = call.args[0], call.args[1], call.kwargs["parts"]
                self.assertEqual(game.state, WAIT_CHALLENGE)
                self.assertEqual(game.restart_beats, source.restart)  # restarted at the fist
                self.assertEqual(len(parts), 1 if separate else 0)  # the IMU, read anyway
                self.assertIs(game.challenge.imu, parts[0] if separate else source)

    def test_duel_needs_the_palm_calibration(self):
        with self.assertRaisesRegex(SystemExit, "calibrate_palm.py --pid g01"):
            self.run_main("imu-fake", palm_up=None)


# --- tools/calibrate_palm.py --------------------------------------------------------------------

class CalibratePalm(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.t = 0.0

    def now(self):  # a pretend clock: every look moves it on 5 ms
        self.t += 0.005
        return self.t

    def run_tool(self, imu, turned):
        return calibrate_palm.calibrate("g01", imu, ask=lambda _: "", out=quiet,
                                        folder=self.folder, seconds=0.1,
                                        sleep=lambda s: None, now=self.now, turned=turned)

    def test_saves_both_and_keeps_the_fingers(self):
        save_calibration(make_calibration("g01", {"index": 1.5, "ring": 1.6},
                                          {"index": 0.6, "ring": 0.7}), self.folder)
        imu = calibrate_palm.TurningIMU()
        vectors = self.run_tool(imu, imu.turn)
        self.assertAlmostEqual(vectors["down"][2], 1.0)
        self.assertAlmostEqual(vectors["up"][2], -1.0)
        cal = load_glove_calibration("g01", self.folder)
        self.assertEqual(cal.open_v, {"index": 1.5, "ring": 1.6})  # the fingers are kept
        self.assertAlmostEqual(cal.palm_up[2], -1.0)
        save_calibration(make_calibration("g01", {"index": 1.4, "ring": 1.6},
                                          {"index": 0.6, "ring": 0.7}), self.folder)
        self.assertEqual(load_glove_calibration("g01", self.folder).palm_up, cal.palm_up)

    def test_refuses_two_poses_too_close(self):
        imu = calibrate_palm.TurningIMU()
        with self.assertRaisesRegex(ValueError, "only 0 degrees apart"):
            self.run_tool(imu, None)  # never turned over
        self.assertFalse((self.folder / "g01.json").exists())

    def test_the_file(self):
        imu = calibrate_palm.TurningIMU()
        self.run_tool(imu, imu.turn)
        data = json.loads((self.folder / "g01.json").read_text())
        self.assertEqual(sorted(data), ["palm_down", "palm_up", "pid", "saved"])


if __name__ == "__main__":
    unittest.main()

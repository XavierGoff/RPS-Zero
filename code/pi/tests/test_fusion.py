"""Camera + glove fusion (fusion.py), the game deciding on the fused reading, the
play-test CSV columns, and main.py's --glove flags.

The rule: a faulted glove, or one less confident than glove_min_conf (0.3), is
left out (camera only); no camera prediction means the glove alone; otherwise
camera * max(glove, glove_floor) ** glove_weight, renormalised.

The default chant (tests/helpers.chant): SHOOT predicted at 2.5 s, confirmed at
2.58 s. The scripted human pumps a fist from 0.9 s and shows their throw at 2.53 s.

Run from pi/:  python -m unittest tests.test_fusion -v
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
from config import CONFIG, GESTURES, Config
from control.play_test import PlayTest
from control.state_machine import run
from fusion import fuse, fused_reading
from glove.fake_glove import FakeGlove
from glove.flex import Glove
from tests.helpers import RING_FAULT, NoVision, chant, glove_reading, make_game, play
from vision.gesture import GesturePrediction

CAMERA_PAPER = {"rock": 0.1, "paper": 0.7, "scissors": 0.1, "none": 0.1}
GLOVE_PAPER = {"rock": 0.1, "paper": 0.8, "scissors": 0.1}
GLOVE_SCISSORS = {"rock": 0.1, "paper": 0.1, "scissors": 0.8}
CAMERA_SURE_PAPER = {"rock": 0.05, "paper": 0.85, "scissors": 0.05, "none": 0.05}
GLOVE_SURE_SCISSORS = {"rock": 0.025, "paper": 0.025, "scissors": 0.95}  # below the 0.05 floor

FIST = (0.9, "rock", 0.95)            # the camera sees the pumping fist...
GLOVE_FIST = (0.9, "rock", 0.8, 0.9)  # ...and so does the glove
THROW_AT = 2.53                       # the human shows their throw (SHOOT predicted at 2.5 s)


def top(probs):
    """(label, probability) of the most likely label."""
    label = max(probs, key=probs.get)
    return label, probs[label]


# --- The rule ------------------------------------------------------------------------

class TheRule(unittest.TestCase):
    def test_faulted_glove_means_camera_only(self):
        self.assertEqual(fuse(CAMERA_PAPER, GLOVE_SCISSORS, 0.9, glove_fault=True), CAMERA_PAPER)

    def test_low_confidence_glove_means_camera_only(self):
        self.assertEqual(fuse(CAMERA_PAPER, GLOVE_SCISSORS, 0.29, glove_fault=False),
                         CAMERA_PAPER)

    def test_glove_at_the_threshold_is_used(self):
        self.assertNotEqual(fuse(CAMERA_PAPER, GLOVE_SCISSORS, 0.3, glove_fault=False),
                            CAMERA_PAPER)

    def test_agreeing_raises_the_confidence(self):
        fused = fuse(CAMERA_PAPER, GLOVE_PAPER, 0.9, glove_fault=False)
        label, p = top(fused)
        self.assertEqual(label, "paper")
        self.assertGreater(p, CAMERA_PAPER["paper"])
        self.assertAlmostEqual(p, 0.9 * 0.56 / 0.58)  # 0.7 x 0.8, of the camera's 0.9 for r/p/s
        self.assertAlmostEqual(sum(fused.values()), 1)

    def test_disagreeing_unsure_glove_leaves_the_sure_camera_to_win(self):
        fused = fuse(CAMERA_SURE_PAPER, GLOVE_SURE_SCISSORS, 0.29, glove_fault=False)
        self.assertEqual(top(fused), ("paper", 0.85))

    def test_disagreeing_confident_glove_can_win(self):
        fused = fuse(CAMERA_SURE_PAPER, GLOVE_SURE_SCISSORS, 0.9, glove_fault=False)
        self.assertEqual(top(fused)[0], "scissors")
        # paper: 0.85 x 0.05 (its 0.025 floored); scissors: 0.05 x 0.95; of the camera's 0.95
        self.assertAlmostEqual(fused["paper"], 0.95 * 0.0425 / 0.0925)
        self.assertAlmostEqual(fused["scissors"], 0.95 * 0.0475 / 0.0925)
        self.assertAlmostEqual(sum(fused.values()), 1)

    def test_floor_stops_one_glove_score_vetoing_a_class(self):
        """A finger read as fully bent or straight scores a class exactly 0."""
        camera = {"rock": 0.02, "paper": 0.94, "scissors": 0.02, "none": 0.02}
        glove = {"rock": 0.0, "paper": 0.0, "scissors": 1.0}
        self.assertEqual(fuse(camera, glove, 1.0, False, floor=0.0)["paper"], 0.0)  # vetoed
        fused = fuse(camera, glove, 1.0, False)  # the default glove_floor, 0.05
        self.assertAlmostEqual(fused["paper"], 0.98 * 0.047 / 0.068)
        self.assertEqual(top(fused)[0], "paper")  # a sure camera still wins

    def test_weight_zero_ignores_the_glove(self):
        fused = fuse(CAMERA_PAPER, GLOVE_SCISSORS, 0.9, glove_fault=False, weight=0.0)
        for label, p in CAMERA_PAPER.items():
            self.assertAlmostEqual(fused[label], p, msg=label)

    def test_a_lower_weight_gives_the_glove_less_pull(self):
        full = fuse(CAMERA_SURE_PAPER, GLOVE_SURE_SCISSORS, 0.9, glove_fault=False)
        half = fuse(CAMERA_SURE_PAPER, GLOVE_SURE_SCISSORS, 0.9, glove_fault=False, weight=0.5)
        self.assertLess(half["scissors"], full["scissors"])
        self.assertEqual(top(half)[0], "paper")

    def test_no_camera_means_glove_alone(self):
        self.assertEqual(fuse(None, GLOVE_PAPER, 0.9, glove_fault=False), GLOVE_PAPER)

    def test_no_camera_and_no_usable_glove_gives_nothing(self):
        self.assertIsNone(fuse(None, GLOVE_PAPER, 0.9, glove_fault=True))
        self.assertIsNone(fuse(None, GLOVE_PAPER, 0.1, glove_fault=False))

    def test_the_camera_none_share_is_kept(self):
        """The glove can't tell whether a hand is in view, only what shape it makes."""
        self.assertAlmostEqual(fuse(CAMERA_PAPER, GLOVE_PAPER, 0.9, False)["none"], 0.1)

    def test_an_uninformative_glove_changes_nothing(self):
        fused = fuse(CAMERA_PAPER, {g: 1 / 3 for g in GESTURES}, 0.9, glove_fault=False)
        for label, p in CAMERA_PAPER.items():
            self.assertAlmostEqual(fused[label], p, msg=label)

    def test_without_a_floor_a_glove_ruling_out_every_camera_gesture_means_camera_only(self):
        camera = {"rock": 0.5, "paper": 0.5, "scissors": 0.0, "none": 0.0}
        glove = {"rock": 0.0, "paper": 0.0, "scissors": 1.0}
        self.assertEqual(fuse(camera, glove, 1.0, glove_fault=False, floor=0.0), camera)

    def test_the_glove_alone_is_floored_too(self):
        alone = fuse(None, GLOVE_SURE_SCISSORS, 0.9, glove_fault=False)
        self.assertAlmostEqual(alone["paper"], 0.05 / 1.05)
        self.assertAlmostEqual(sum(alone.values()), 1)

    def test_the_inputs_are_not_changed(self):
        camera, glove = dict(CAMERA_PAPER), dict(GLOVE_PAPER)
        fuse(camera, glove, 0.9, glove_fault=False)
        self.assertEqual((camera, glove), (CAMERA_PAPER, GLOVE_PAPER))


# --- From the game's readings -------------------------------------------------------------

class FromTheReadings(unittest.TestCase):
    """fused_reading(): a camera GesturePrediction and a GloveReading -> what the policy sees."""

    def setUp(self):
        self.now = 3.0
        self.camera = GesturePrediction.from_probs(CAMERA_PAPER, t_capture=self.now - 0.02)

    def test_fused_prediction_keeps_the_camera_frame_time(self):
        f = fused_reading(self.camera, glove_reading("paper", t=self.now - 0.003), self.now, CONFIG)
        self.assertTrue(f.glove_used)
        self.assertEqual(f.source, "camera+glove")
        self.assertEqual(f.reading.label, "paper")
        self.assertAlmostEqual(f.reading.confidence, 0.9 * 0.56 / 0.58)
        self.assertEqual(f.reading.t_capture, self.camera.t_capture)  # holds count camera frames
        self.assertEqual(set(f.reading.probs), {"rock", "paper", "scissors", "none"})

    def test_faulted_finger_means_camera_only_and_says_why(self):
        f = fused_reading(self.camera, glove_reading("fault", confidence=0.0, t=self.now),
                          self.now, CONFIG)
        self.assertFalse(f.glove_used)
        self.assertIs(f.reading, self.camera)
        self.assertEqual(f.glove_fault, f"ring: {RING_FAULT}")

    def test_low_confidence_is_not_a_fault(self):
        f = fused_reading(self.camera, glove_reading("scissors", confidence=0.2, t=self.now),
                          self.now, CONFIG)
        self.assertFalse(f.glove_used)
        self.assertIs(f.reading, self.camera)
        self.assertEqual(f.glove_fault, "")

    def test_no_glove_reading_yet_counts_as_a_fault(self):
        f = fused_reading(self.camera, None, self.now, CONFIG)
        self.assertIs(f.reading, self.camera)
        self.assertEqual(f.glove_fault, "no glove reading yet")

    def test_weight_and_floor_come_from_the_config(self):
        f = fused_reading(self.camera, glove_reading("scissors", t=self.now), self.now,
                          Config(glove_weight=0.0))
        for label, p in CAMERA_PAPER.items():
            self.assertAlmostEqual(f.reading.probs[label], p, msg=label)

    def test_stale_glove_counts_as_a_fault(self):
        """A hung I2C bus leaves latest() returning an old sample."""
        f = fused_reading(self.camera, glove_reading("scissors", t=self.now - 0.5), self.now, CONFIG)
        self.assertIs(f.reading, self.camera)
        self.assertEqual(f.glove_fault, "stale glove reading (500 ms old)")

    def test_no_camera_means_glove_alone_at_the_sample_time(self):
        sample = glove_reading("paper", t=self.now - 0.003)
        f = fused_reading(None, sample, self.now, CONFIG)
        self.assertEqual(f.source, "glove")
        self.assertEqual((f.reading.label, f.reading.probs["none"]), ("paper", 0.0))
        self.assertAlmostEqual(f.reading.confidence, 0.8)
        self.assertEqual(f.reading.t_capture, sample.t_ns / 1e9)

    def test_no_camera_and_a_faulted_glove_gives_no_reading(self):
        f = fused_reading(None, glove_reading("fault", confidence=0.0, t=self.now), self.now,
                          CONFIG)
        self.assertIsNone(f.reading)
        self.assertEqual(f.source, "")


# --- In the game ---------------------------------------------------------------------------

class TheGameDecidesOnTheFusedReading(unittest.TestCase):
    """HoldPolicy acts on the fused reading, with the same hold times."""

    def round_with(self, camera, glove_throw=None, vision=None):
        items, self.pred, _ = chant()
        glove_rows = None if glove_throw is None else [GLOVE_FIST, (THROW_AT, *glove_throw)]
        g = make_game([FIST, (THROW_AT, *camera)], items, vision=vision, glove_rows=glove_rows,
                      rock_commit_ms=None)  # the fused reading itself (early rock: test_early_rock)
        play(g)
        return g, g.log.rounds[0]

    def test_unsure_camera_alone_falls_back(self):
        _, r = self.round_with(("paper", 0.55))  # below min_confidence (0.6)
        self.assertEqual(r.decision.fallback, "low confidence (0.55)")
        self.assertIsNone(r.fusion)  # no glove, no fusion

    def test_agreeing_glove_lets_the_hand_commit_with_the_usual_hold(self):
        g, r = self.round_with(("paper", 0.55), ("paper", 0.8, 0.9))
        d = r.decision
        self.assertEqual(d.how, "paper on 3 frames in a row (25 ms at 120 fps)")  # same hold
        self.assertEqual(d.move, "scissors")
        self.assertAlmostEqual(d.reading.confidence, 0.85 * 0.44 / 0.47)
        self.assertTrue(r.fusion.glove_used)
        self.assertLess(d.t, self.pred + 0.08)  # not at the deadline

    def test_faulted_glove_means_camera_only(self):
        _, r = self.round_with(("paper", 0.55), ("fault", 1 / 3, 0.0))
        self.assertEqual(r.decision.fallback, "low confidence (0.55)")  # as without the glove
        self.assertFalse(r.fusion.glove_used)
        self.assertEqual(r.fusion.glove_fault, f"ring: {RING_FAULT}")

    def test_low_confidence_glove_means_camera_only(self):
        _, r = self.round_with(("paper", 0.55), ("paper", 0.8, 0.2))
        self.assertEqual(r.decision.fallback, "low confidence (0.55)")
        self.assertFalse(r.fusion.glove_used)

    def test_disagreeing_glove_stops_a_commit_the_camera_alone_would_make(self):
        _, alone = self.round_with(("paper", 0.7))
        self.assertEqual(alone.decision.fallback, "")  # the camera alone commits on paper
        _, r = self.round_with(("paper", 0.7), ("scissors", 0.8, 0.9))
        self.assertEqual(r.decision.fallback, "low confidence (0.45)")

    def test_no_camera_means_the_glove_decides_alone(self):
        g, r = self.round_with(("paper", 0.9), ("paper", 0.8, 0.9), vision=NoVision())
        d = r.decision
        self.assertEqual((d.move, d.fallback), ("scissors", ""))
        self.assertTrue(d.how.startswith("paper on "), d.how)
        self.assertEqual(r.fusion.source, "glove")

    def test_the_glove_is_started_and_stopped(self):
        g, _ = self.round_with(("paper", 0.9), ("paper", 0.8, 0.9))
        self.assertTrue(g.glove.started)
        self.assertTrue(g.glove.stopped)

    def test_decide_line_shows_both(self):
        g, _ = self.round_with(("paper", 0.55), ("paper", 0.8, 0.9))
        decide = next(line for line in g.lines if "DECIDE" in line)
        self.assertIn("camera paper 0.55 + glove paper 0.80 (conf 0.90) -> paper 0.80", decide)


class TheGloveDuringThePump(unittest.TestCase):
    """The glove sees the pumping fist as a confident rock from before beat 1. A fist
    only counts as rock on readings captured once SHOOT is confirmed
    (DecisionPolicy.shows_throw), and rock needs rock_hold_ms, so whatever the camera
    says, no decision can come before confirmed + rock_hold_ms. (The hold counts
    frames, the first at 0 ms, so it is one frame gap shorter than that.) This is the
    rule with early rock off: with it, a fist still showing at SHOOT - rock_commit_ms
    is committed on purpose, and revised if the hand opens in time (test_early_rock)."""

    def test_confident_fist_through_the_pump_does_not_commit_early(self):
        items, pred, confirmed = chant()
        for name, vision, camera in [("camera sees 'none'", None, ("none", 0.95)),
                                     ("camera weakly 'none'", None, ("none", 0.3)),  # fused: rock 0.63
                                     ("no camera prediction", NoVision(), ("none", 0.95))]:
            with self.subTest(name):
                g = make_game([(0.9, *camera)], items, vision=vision, rock_commit_ms=None,
                              glove_rows=[(0.9, "rock", 0.95, 0.9)])
                play(g)
                r = g.log.rounds[0]
                window_opens = confirmed + CONFIG.rock_hold_ms / 1000 - 1 / r.vision_fps
                self.assertGreater(r.decision.t, window_opens, r.decision.how)


# --- The play-test CSV -------------------------------------------------------------------------

FUSION_COLUMNS = ["cam_p_rock", "cam_p_paper", "cam_p_scissors", "cam_p_none",
                  "glove_p_rock", "glove_p_paper", "glove_p_scissors", "glove_conf",
                  "glove_fault", "fused_p_rock", "fused_p_paper", "fused_p_scissors",
                  "fused_p_none"]


class PlayTestColumns(unittest.TestCase):
    def play(self, camera, glove_throw=None, guesser="camera"):
        items, pred, _ = chant()
        glove_rows = None if glove_throw is None else [GLOVE_FIST, (THROW_AT, *glove_throw)]
        g = make_game([FIST, (THROW_AT, *camera)], items, glove_rows=glove_rows,
                      rock_commit_ms=None)  # the columns as the fused reading sets them
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = []
        pt = PlayTest("p01", Path(folder.name) / "play_test.csv", ask=lambda _: "p",
                      out=out.append, guesser=guesser)
        run(g.game, g.audio, g.hand, g.vision, g.log, after_round=pt.after_round)
        with open(pt.csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return SimpleNamespace(row=rows[0], out=out, pt=pt, pred=pred, g=g)

    def test_every_fusion_column_with_the_glove(self):
        t = self.play(("paper", 0.55), ("paper", 0.8, 0.9), guesser="camera+glove")
        row = t.row
        self.assertEqual({k: row[k] for k in FUSION_COLUMNS}, {
            "cam_p_rock": "0.150", "cam_p_paper": "0.550", "cam_p_scissors": "0.150",
            "cam_p_none": "0.150",
            "glove_p_rock": "0.100", "glove_p_paper": "0.800", "glove_p_scissors": "0.100",
            "glove_conf": "0.90", "glove_fault": "",
            "fused_p_rock": "0.027", "fused_p_paper": "0.796", "fused_p_scissors": "0.027",
            "fused_p_none": "0.150"})
        d = t.g.log.rounds[0].decision
        self.assertEqual((row["vision_guess"], row["confidence"], row["hand_move"]),
                         ("paper", "0.80", "scissors"))  # what the hand acted on: the fused reading
        self.assertEqual(row["decided_vs_shoot_ms"], str(round((d.t - t.pred) * 1000)))
        self.assertTrue(any(line.startswith("ROUND 1  camera+glove: PAPER (0.80)")
                            for line in t.out))
        self.assertIn("camera+glove accuracy", "\n".join(t.pt.summary()))

    def test_glove_fault_is_logged(self):
        row = self.play(("paper", 0.55), ("fault", 1 / 3, 0.0)).row
        self.assertEqual(row["glove_fault"], f"ring: {RING_FAULT}")
        self.assertEqual(row["glove_conf"], "0.00")
        self.assertEqual(row["fused_p_paper"], "0.550")  # = the camera's

    def test_without_the_glove_only_the_camera_columns(self):
        row = self.play(("paper", 0.9)).row
        self.assertEqual(row["cam_p_paper"], "0.900")
        self.assertEqual([k for k in FUSION_COLUMNS if not k.startswith("cam_") and row[k]], [])


# --- main.py --------------------------------------------------------------------------------

class GloveFlags(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                contextlib.redirect_stderr(io.StringIO()):
            return main.parse_args()

    def test_off_by_default(self):
        args = self.parse()
        self.assertEqual(args.glove, "off")
        self.assertIsNone(main.make_glove(args, CONFIG))

    def test_live_with_a_pid(self):
        args = self.parse("--glove", "live", "--glove-pid", "p01")
        self.assertEqual((args.glove, args.glove_pid), ("live", "p01"))

    def test_refused(self):
        for argv in (["--glove", "live"],          # whose calibration?
                     ["--glove-pid", "p01"],       # without a glove
                     ["--glove", "glass"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self.parse(*argv)

    def test_fake_is_the_sampler_on_the_fake_glove(self):
        glove = main.make_glove(self.parse("--glove", "fake"), CONFIG)
        self.assertIsInstance(glove, Glove)
        self.assertIsInstance(glove.source, FakeGlove)
        self.assertEqual(glove.cal.pid, "fake")  # the fake glove's own volts

    def test_live_without_the_adc_stops_with_a_hint(self):
        class NoChip:
            def __init__(self, **kwargs):
                self.dry_run = True

        args = self.parse("--glove", "live", "--glove-pid", "p01")
        with mock.patch("glove.ads1115.ADS1115", NoChip), \
                self.assertRaisesRegex(SystemExit, "--glove fake"):
            main.make_glove(args, CONFIG)


if __name__ == "__main__":
    unittest.main()

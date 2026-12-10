"""The camera window (main.py --show, vision/display.py): it changes nothing in the
game, shows the cue and the result, draws at most every 33 ms, q stops the game as
Ctrl+C does, and show() is timed. Also --show's flags, and, with OpenCV (the Pi
has it), Display's drawing and tools/camera_view.py's snapshot.

The game tests use a fake Display on a SimClock: no OpenCV or screen needed.

Run from pi/:  python -m unittest tests.test_display -v
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import main
from control.metronome import Metronome
from control.state_machine import run
from tests.helpers import chant, make_game
from vision.display import SHOW_EVERY_S, CameraWindow, Display, StreamDisplay, cv2
from vision.gesture import GesturePrediction

SCRIPT = [(0.9, "rock", 0.95), (2.53, "paper", 0.9)]  # pumps a fist, shows paper after SHOOT
HAND_WINS = "YOU: paper   HAND: scissors   -> HAND WINS"


class Framed:
    """The game's FakeVision with what the window needs of RealVision: latest_frame()
    (a blank frame at the newest prediction's capture time) and rates()."""

    def __init__(self, vision):
        self.vision = vision

    def latest(self):
        return self.vision.latest()

    def latest_frame(self):
        p = self.vision.latest()
        return None if p is None else (np.zeros((240, 320), np.uint8), p.t_capture)

    def rates(self):
        return 120.0, 120.0


class FakeDisplay:
    """Stands in for Display: records each show() as (time, cue, result, wait), and
    returns "q" from the first show() at or after q_at."""

    def __init__(self, clock, q_at=None):
        self.clock, self.q_at = clock, q_at
        self.shown, self.closed = [], False

    def show(self, frame, prediction, cue, result, fps, wait):
        self.shown.append((self.clock.now(), cue, result, wait))
        return "q" if self.q_at is not None and self.clock.now() >= self.q_at else None

    def close(self):
        self.closed = True


class FakeStream:
    """Stands in for vision.stream.Stream: keeps what it is handed, draws nothing."""

    def __init__(self, clock):
        self.clock, self.put_at, self.stopped = clock, [], False

    def put(self, item):
        self.put_at.append(self.clock.now())

    def stop(self):
        self.stopped = True


class NoDrawing:
    """A Display that must not be drawn with in the game loop."""

    def draw(self, *args):
        raise AssertionError("the game loop drew the picture; only the stream should")


def play(show, q_at=None, stream=False):
    """One chant round through run(): with the window (show=True), the stream
    (stream=True), or neither."""
    g = make_game(SCRIPT, chant()[0], cue=True)
    g.window = None
    if show or stream:
        display = (StreamDisplay(FakeStream(g.clock), NoDrawing()) if stream
                   else FakeDisplay(g.clock, q_at))
        g.window = CameraWindow(display, Framed(g.vision), g.clock, g.game.cue,
                                say=lambda message: g.log.say("WINDOW", message))
    run(g.game, g.audio, g.hand, g.vision, g.log, window=g.window)
    return g


class InTheGame(unittest.TestCase):
    def test_the_window_changes_nothing_in_the_game(self):
        plain, shown = play(show=False), play(show=True)
        self.assertGreater(len(shown.window.display.shown), 50)
        self.assertEqual(shown.hand.history, plain.hand.history)  # same moves, same times
        self.assertEqual(shown.game.transitions, plain.game.transitions)
        self.assertEqual(shown.cues, plain.cues)

    def test_at_most_every_33_ms(self):
        times = [t for t, *_ in play(show=True).window.display.shown]
        self.assertGreaterEqual(min(b - a for a, b in zip(times, times[1:])), SHOW_EVERY_S - 1e-9)

    def test_shows_the_cue_while_current_and_the_result(self):
        g = play(show=True)
        shown = g.window.display.shown
        cues = [cue for _, cue, *_ in shown if cue]
        self.assertEqual([c for i, c in enumerate(cues) if i == 0 or cues[i - 1] != c],
                         ["ROCK", "PAPER", "SCISSORS", "SHOOT!"])
        (shoot_t, _), = [(t, line) for t, line in g.cues if "S H O O T" in line]
        first_shoot = min(t for t, cue, *_ in shown if cue == "SHOOT!")
        self.assertLess(first_shoot - shoot_t, SHOW_EVERY_S + 1e-9)  # on screen within 33 ms
        self.assertEqual(shown[-1][2], HAND_WINS)  # the result, once judged
        self.assertIsNone(shown[-1][1])            # the result ends SHOOT!
        self.assertEqual({wait for *_, wait in shown}, {None})  # the chant: no next round known

    def test_q_stops_the_game_as_ctrl_c_does(self):
        g = play(show=True, q_at=2.2)  # beat 3 came at 2.09 s: a round is in play
        ready = next(line for line in g.lines if "] READY " in line)  # the tag, not the pose
        self.assertIn("(Ctrl+C, or q in the camera window, to stop)", ready)
        self.assertTrue(any("STOP" in line and "q in the camera window" in line
                            for line in g.lines))
        self.assertEqual([r.outcome for r in g.log.rounds], ["interrupted"])
        self.assertEqual([c for _, c in g.hand.history][-2:], ["safe_stop", "release"])
        self.assertTrue(g.window.display.closed)

    def test_show_is_timed_and_said_on_stop(self):
        g = play(show=True)
        n = len(g.window.display.shown)
        self.assertEqual(g.window.shows, n)
        self.assertIn(f"WINDOW {n} frames shown, ", g.lines[-1])
        self.assertIn(" ms per show() on average", g.lines[-1])


class Streamed(unittest.TestCase):
    def test_streaming_changes_nothing_in_the_game(self):
        plain, streamed = play(show=False), play(show=False, stream=True)
        stream = streamed.window.display.stream
        self.assertGreater(len(stream.put_at), 50)  # handed a picture to draw...
        self.assertGreaterEqual(min(b - a for a, b in zip(stream.put_at, stream.put_at[1:])),
                                SHOW_EVERY_S - 1e-9)  # ...at most every 33 ms
        self.assertEqual(streamed.hand.history, plain.hand.history)  # same moves, same times
        self.assertEqual(streamed.game.transitions, plain.game.transitions)
        self.assertTrue(stream.stopped)  # stopped with the game

    def test_no_q_to_press(self):
        g = play(show=False, stream=True)
        ready = next(line for line in g.lines if "] READY " in line)
        self.assertIn("(Ctrl+C to stop)", ready)


class WithTheMetronome(unittest.TestCase):
    def test_ready_and_a_bar_that_fills_until_the_next_round(self):
        # READY at 0 and 4.5 s, beat 1 at 1.0 and 5.5 s, SHOOT at 2.5 s
        g = make_game([(0.0, "rock", 0.95), (2.53, "paper", 0.9)], [], beat_source="METRO",
                      cue=True)
        metro = Metronome(clock=g.clock)
        display = FakeDisplay(g.clock, q_at=6.0)  # q ends the (endless) metronome
        window = CameraWindow(display, Framed(g.vision), g.clock, g.game.cue, rounds=metro,
                              say=lambda message: None)
        run(g.game, metro, g.hand, g.vision, g.log, window=window)
        result_t = next(t for t, line in g.cues if line.startswith("YOU:"))  # 3.17 s
        for t, cue, _, wait in display.shown:
            if t < 0.99:                                   # before round 1: READY, the bar fills
                self.assertEqual(cue, "READY")
                self.assertAlmostEqual(wait, t / 1.0)
            elif 1.01 < t < 2.49 or t > 5.51:              # in a round: no bar
                self.assertIsNone(wait)
            elif 2.51 < t < 5.49:                          # SHOOT to the next beat 1
                self.assertAlmostEqual(wait, (t - 2.5) / 3.0)
                expected = "SHOOT!" if t < result_t else "READY" if t > 4.51 else None
                self.assertEqual(cue, expected, t)         # READY two beats before beat 1


class ShowFlag(unittest.TestCase):
    def parse(self, *argv, env=None):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["main.py", *argv]), \
                mock.patch.dict(os.environ, env or {}, clear=True), \
                contextlib.redirect_stderr(stderr):
            try:
                return main.parse_args()
            except SystemExit:
                raise SystemExit(stderr.getvalue())

    def test_only_with_the_real_camera(self):
        with self.assertRaisesRegex(SystemExit, "needs --vision real"):
            self.parse("--show", env={"DISPLAY": ":0"})

    def test_refused_without_a_screen(self):
        with self.assertRaisesRegex(SystemExit, "DISPLAY=:0"):
            self.parse("--vision", "real", "--show")  # no DISPLAY, no WAYLAND_DISPLAY

    def test_stream_needs_no_screen_but_the_real_camera(self):
        self.assertTrue(self.parse("--vision", "real", "--stream").stream)  # no DISPLAY here
        with self.assertRaisesRegex(SystemExit, "needs --vision real"):
            self.parse("--stream")
        with self.assertRaisesRegex(SystemExit, "choose one"):
            self.parse("--vision", "real", "--stream", "--show", env={"DISPLAY": ":0"})

    def test_with_a_screen(self):
        for env in ({"DISPLAY": ":0"}, {"WAYLAND_DISPLAY": "wayland-0"}):
            with self.subTest(env=env):
                self.assertTrue(self.parse("--vision", "real", "--show", env=env).show)


FRAME = np.random.default_rng(0).integers(0, 256, (240, 320), dtype=np.uint8)
PAPER = GesturePrediction.from_probs({"rock": 0.02, "paper": 0.88, "scissors": 0.06,
                                      "none": 0.04}, 0.0)


@unittest.skipUnless(cv2, "needs OpenCV (the Pi has it)")
class Drawing(unittest.TestCase):
    def test_draws_on_a_copy_scaled_up_2x(self):
        before = FRAME.copy()
        d = Display()
        for frame in (FRAME, np.repeat(FRAME[..., None], 3, axis=-1)):  # grey, BGR
            for args in ((None, None, None, (None, None)),  # nothing known yet
                         (PAPER, "SHOOT!", "NO RESULT: " + "a long reason " * 8, (147.0, 99.0))):
                image = d.draw(frame, *args)
                self.assertEqual((image.shape, image.dtype), ((480, 640, 3), np.uint8))
        np.testing.assert_array_equal(FRAME, before)

    def test_the_wait_bar_fills_from_the_left(self):
        d = Display()
        bar = d.draw(FRAME, wait=0.25)[-3]  # a row inside the bar, 8 px along the bottom
        self.assertEqual((tuple(bar[10]), tuple(bar[630])), ((122, 175, 27), (60, 60, 60)))
        no_bar = d.draw(FRAME)[-3]          # no wait: the frame itself
        self.assertEqual(tuple(no_bar[10]), (FRAME[238, 5],) * 3)

    def test_camera_view_snapshot(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from camera_view import snapshot

        class OneFrame:
            def latest_frame(self):
                return FRAME, 1.0

            def latest(self):
                return PAPER

            def rates(self):
                return 147.0, 140.0

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "out.png"
            snapshot(OneFrame(), Display(), path, wait_s=0)
            self.assertEqual(cv2.imread(str(path)).shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()

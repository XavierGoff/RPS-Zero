"""tools/record_pi.py --headless: the cues are printed at the moments the window
would show them, and what is saved is identical to the window version. A fake
camera and a fake clock drive both versions; the window's imshow and waitKey are
stubbed out, so no screen is needed.

record_pi uses OpenCV (the Pi has it): skipped without.

Run from pi/:  python -m unittest tests.test_record_pi -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None
if cv2 is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import record_pi as rp

FPS = 100.0
BPM = 240  # beats 0.25 s apart, so a recording is short


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeCamera:
    """Frames at FPS, as vision.capture.Camera gives them: read() returns the next one
    (BGR, its timestamp, its id) and moves the clock to just after it."""

    def __init__(self, clock):
        self.clock, self.k = clock, 0

    def read(self, newer_than=None, timeout=1.0):
        self.k += 1
        t = 100.0 + self.k / FPS
        self.clock.t = t + 0.0005
        return np.full((240, 320, 3), self.k % 251, np.uint8), t, self.k


class FakeStream:
    def __init__(self):
        self.count, self.last, self.stopped = 0, None, False

    def put(self, item):
        self.count, self.last = self.count + 1, item

    def stop(self):
        self.stopped = True


def word(line):
    """A big cue line's words without the spaces and the bell: "GETREADY3", "ROCK"."""
    return line.strip("=\a ").replace(" ", "")


@unittest.skipUnless(cv2, "needs OpenCV (record_pi uses it; the Pi has it)")
class Headless(unittest.TestCase):
    def record(self, screen=None):
        """show_prompt + record_round, as main() runs them, on a fresh fake camera:
        in the window (screen None, imshow and waitKey stubbed out) or headless.
        Returns (prompt time, clip, lines printed as (time, line), stream)."""
        clock = FakeClock()
        cam = FakeCamera(clock)
        printed, stream = [], FakeStream()
        if screen == "headless":
            screen = rp.HeadlessScreen(stream, out=lambda line: printed.append((clock(), line)),
                                       sleep=lambda s: None)
        else:
            screen = rp.WindowScreen()
        with mock.patch.object(rp.cv2, "imshow"), \
                mock.patch.object(rp.cv2, "waitKey", return_value=-1):
            prompt_time = rp.show_prompt(cam, "paper", screen, clock)
            clip = rp.record_round(cam, BPM, "paper", screen, clock)
        clip["audio_onsets"] = []
        return prompt_time, clip, printed, stream

    def test_cues_printed_when_the_window_shows_them(self):
        _, window, _, _ = self.record()
        _, clip, printed, _ = self.record("headless")
        self.assertEqual(printed[0][1], "NEXT: show PAPER")
        cues = printed[1:]
        self.assertEqual([word(line) for _, line in cues],
                         [step.replace(" ", "") for step in rp.COUNT_IN + rp.CUES])
        self.assertTrue(all(line.endswith("\a") for _, line in cues))  # each with the bell
        # ROCK, PAPER, SCISSORS, SHOOT: printed exactly at their cue_times, as the window's
        self.assertEqual([t for t, _ in cues[len(rp.COUNT_IN):]], list(clip["cue_times"]))
        np.testing.assert_array_equal(clip["cue_times"], window["cue_times"])
        beat = 60 / BPM
        count_start = clip["start"] + rp.LEAD_IN - len(rp.COUNT_IN) * beat
        for i, (t, _) in enumerate(cues):  # each on the first frame of its beat
            due = count_start + i * beat
            self.assertTrue(due <= t < due + 1 / FPS + 0.001, (i, t, due))

    def test_saved_files_identical_to_the_window_version(self):
        saved = []
        with tempfile.TemporaryDirectory() as folder:
            for screen in (None, "headless"):
                prompt_time, clip, _, _ = self.record(screen)
                out = Path(folder) / str(screen)
                out.mkdir()
                rp.save_clip(out, SimpleNamespace(person="g01", bpm=BPM), "paper", clip,
                             prompt_time, {"gain": 63, "exposure": 60})
                with np.load(out / "paper_000.npz") as z:
                    arrays = {k: z[k] for k in z.files}
                meta = json.loads((out / "meta.jsonl").read_text())
                meta.pop("date")  # when it was saved
                saved.append((arrays, meta))
        (window, window_meta), (headless, headless_meta) = saved
        self.assertEqual(sorted(window), sorted(headless))
        for key in window:
            np.testing.assert_array_equal(window[key], headless[key], key)
        self.assertEqual(window_meta, headless_meta)
        self.assertGreater(len(window["frames"]), 200)

    def test_the_stream_gets_the_preview(self):
        _, _, _, stream = self.record("headless")
        self.assertGreater(stream.count, 200)
        self.assertEqual(stream.last().shape, (480, 640, 3))  # drawn when a viewer asks

    def test_review_is_a_summary_and_keep_or_redo(self):
        lines, answers = [], iter(["x", "R"])
        screen = rp.HeadlessScreen(FakeStream(), out=lines.append, ask=lambda _: next(answers))
        clip = {"frames": np.zeros((441, 2, 2)), "fps": 147.0, "dropped": 3,
                "brightness": 30.0, "cue_times": [1, 2, 3, 4]}
        self.assertEqual(screen.review(clip, "paper"), "redo")  # "x" is asked again
        self.assertEqual(lines, ["paper: 441 frames, 147 fps, 3 dropped  "
                                 "WARNING: too dark (< 60)"])

        def end_of_input(_):
            raise EOFError

        self.assertEqual(rp.HeadlessScreen(FakeStream(), out=lines.append,
                                           ask=end_of_input).review(clip, "paper"), "quit")

    def test_no_screen_and_no_headless_stops_with_a_hint(self):
        with mock.patch.object(sys, "argv", ["record_pi.py", "--person", "g01"]), \
                mock.patch.dict(os.environ, {}, clear=True), \
                self.assertRaisesRegex(SystemExit, "add --headless"):
            rp.main()


if __name__ == "__main__":
    unittest.main()

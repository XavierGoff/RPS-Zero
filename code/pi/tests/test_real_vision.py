"""vision/real_vision.py: the model file round-trips, and RealVision turns frames from
a fake camera into GesturePredictions and records how fast it ran.

No camera, model file or OpenCV needed: the tests write their own (made-up) model
file, and the fake cameras hand out greyscale frames from a clip in data/raw, or
made-up frames without one. The colour-frame check needs OpenCV (the Pi has it).
That training/train_final.py's export gives scikit-learn's probabilities is
checked in training/test_train_final.py (no scikit-learn under pi/).

Run from pi/:  python -m unittest tests.test_real_vision -v
"""

import functools
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from tests.test_vision_contract import VisionContract
from vision.features import N_FEATURES, downsample, hog
from vision.gesture import LABELS, GesturePrediction
from vision.real_vision import HogModel, RealVision, save_model

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
ORDER = ["none", "paper", "rock", "scissors"]  # not LABELS' order: the file's order must count

try:
    import cv2
except ImportError:
    cv2 = None


def write_model(path, labels=ORDER, seed=0):
    """A made-up model file with a real one's shapes. Returns its arrays."""
    rng = np.random.default_rng(seed)
    arrays = dict(mean=rng.random(N_FEATURES) * 0.1, scale=0.05 + rng.random(N_FEATURES) * 0.1,
                  coef=rng.normal(0, 0.05, (len(labels), N_FEATURES)),
                  intercept=rng.normal(0, 0.5, len(labels)))
    save_model(path, **arrays, labels=labels, window=(0.2, 0.7), persons=["p01", "p02"],
               clips=[16, 20], date="2026-12-04 09:00")
    return arrays


@functools.lru_cache
def clip_frames(n=12):
    """n greyscale frames from SHOOT on and their timestamps: from the first clip in
    data/raw, or made up (noise at 147 fps) without one."""
    clips = sorted(RAW.glob("p*/*.npz"))
    if clips:
        with np.load(clips[0]) as z:
            start = int(np.searchsorted(z["timestamps"], z["cue_times"][-1]))
            return z["frames"][start:start + n], z["timestamps"][start:start + n]
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, (n, 240, 320), dtype=np.uint8), 100 + np.arange(n) / 147


class FakeCamera:
    """Hands out frames like vision.capture.Camera: read() gives the next one as
    (frame, timestamp, frame_id), the ids id_step apart (3: the camera moved on two
    frames while inference was busy). After the last, no new frame comes."""

    def __init__(self, frames, stamps, id_step=1):
        self.frames, self.stamps, self.id_step = frames, stamps, id_step
        self.given = 0
        self.closed = False

    def read(self, newer_than=None, timeout=1.0):
        if self.given == len(self.frames):
            time.sleep(0.005)
            raise TimeoutError("No new frame from camera")
        i = self.given
        self.given += 1
        return self.frames[i], self.stamps[i], i * self.id_step

    def close(self):
        self.closed = True


class LiveCamera:
    """A fake camera in real time, for the contract: a new frame every 1/147 s (the
    frames over and over), stamped with time.monotonic() as Camera does. read()
    gives the newest, waiting for one newer than newer_than."""

    def __init__(self, frames, fps=147):
        self.frames, self.period, self.t0 = frames, 1 / fps, time.monotonic()

    def read(self, newer_than=None, timeout=1.0):
        frame_id = int((time.monotonic() - self.t0) / self.period)
        if newer_than is not None and frame_id <= newer_than:
            frame_id = newer_than + 1
            time.sleep(max(0.0, self.t0 + frame_id * self.period - time.monotonic()))
        return self.frames[frame_id % len(self.frames)], self.t0 + frame_id * self.period, frame_id

    def close(self):
        pass


class TempModel(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.npz"


class ModelFile(TempModel):
    def test_round_trip(self):
        arrays = write_model(self.path)
        m = HogModel(self.path)
        for name, array in arrays.items():
            np.testing.assert_array_equal(getattr(m, name), array)
        self.assertEqual((m.labels, m.window, m.persons, m.clips, m.date),
                         (ORDER, (0.2, 0.7), ["p01", "p02"], [16, 20], "2026-12-04 09:00"))
        self.assertIn("trained 2026-12-04 09:00 on 36 clips (p01 16, p02 20)", m.describe())

    def test_probabilities_are_standardise_dot_softmax(self):
        arrays = write_model(self.path)
        frame = clip_frames()[0][0]
        z = (hog(downsample(frame)) - arrays["mean"]) / arrays["scale"]
        e = np.exp(arrays["coef"] @ z + arrays["intercept"])
        expected = dict(zip(ORDER, e / e.sum()))  # each probability under the file's label
        probs = HogModel(self.path).probs(frame)
        self.assertEqual(set(probs), set(LABELS))
        for label in LABELS:
            self.assertAlmostEqual(probs[label], expected[label], places=12)

    def test_a_model_that_does_not_fit_is_refused(self):
        write_model(self.path, labels=["rock", "paper", "scissors"])
        with self.assertRaisesRegex(ValueError, "the game needs"):
            HogModel(self.path)
        with self.assertRaisesRegex(FileNotFoundError, "training/train_final.py"):
            HogModel(self.path.with_name("missing.npz"))


class WithAFakeCamera(TempModel):
    def setUp(self):
        super().setUp()
        write_model(self.path)
        self.frames, self.stamps = clip_frames()
        self.lines = []

    def run_vision(self, camera, model=True):
        """Start RealVision on the camera (without a model if model is False), wait
        until it has used every frame, stop it. Returns (vision, its latest prediction
        before stop())."""
        vision = RealVision(self.path if model else None, camera, say=self.lines.append)
        self.assertIsNone(vision.latest())  # nothing before start()
        vision.start()
        deadline = time.monotonic() + 10
        while vision.frames < len(camera.frames) and time.monotonic() < deadline:
            time.sleep(0.005)
        latest = vision.latest()
        vision.stop()
        return vision, latest

    def test_a_prediction_from_clip_frames(self):
        _, p = self.run_vision(FakeCamera(self.frames, self.stamps))
        self.assertIsInstance(p, GesturePrediction)
        self.assertEqual(p.t_capture, self.stamps[-1])  # the newest frame's own time
        expected = HogModel(self.path).probs(self.frames[-1])
        for label in LABELS:
            self.assertAlmostEqual(p.probs[label], expected[label], places=12)
        self.assertIn("model model.npz, trained 2026-12-04 09:00", self.lines[0])

    def test_the_timing_is_recorded(self):
        camera = FakeCamera(self.frames, self.stamps)
        vision, _ = self.run_vision(camera)
        n = len(self.frames)
        self.assertEqual((vision.frames, vision.skipped), (n, 0))
        self.assertGreater(vision.infer_ms(), 0)
        self.assertAlmostEqual(vision.fps(), (n - 1) / (self.stamps[-1] - self.stamps[0]))
        self.assertTrue(camera.closed)
        self.assertEqual(self.lines[-1], vision.timing())  # said once stopped
        self.assertIn(f"{n} frames processed, {vision.fps():.1f} per second; "
                      f"inference {vision.infer_ms():.1f} ms per frame", self.lines[-1])

    def test_frames_skipped_while_busy_are_counted(self):
        vision, _ = self.run_vision(FakeCamera(self.frames, self.stamps, id_step=3))
        self.assertEqual(vision.skipped, 2 * (len(self.frames) - 1))

    def test_latest_frame_is_the_latest_predictions(self):
        vision, p = self.run_vision(FakeCamera(self.frames, self.stamps))
        frame, t = vision.latest_frame()
        np.testing.assert_array_equal(frame, self.frames[-1])
        self.assertEqual(t, p.t_capture)

    def test_rates_of_the_camera_and_the_model(self):
        vision, _ = self.run_vision(FakeCamera(self.frames, self.stamps, id_step=3))
        camera, model = vision.rates()
        self.assertAlmostEqual(model, (len(self.frames) - 1) / (self.stamps[-1] - self.stamps[0]))
        self.assertAlmostEqual(camera, 3 * model)  # 3 camera frames for each one predicted

    def test_without_a_model_only_the_frames(self):
        vision, p = self.run_vision(FakeCamera(self.frames, self.stamps), model=False)
        self.assertIsNone(p)
        np.testing.assert_array_equal(vision.latest_frame()[0], self.frames[-1])
        self.assertIsNone(vision.rates()[1])
        self.assertEqual(self.lines[0], "no model: frames only")
        self.assertIn("; no model;", self.lines[-1])

    def test_stop_before_start_and_twice(self):
        vision = RealVision(self.path, FakeCamera(self.frames, self.stamps), say=self.lines.append)
        vision.stop()  # never started: nothing to stop
        vision.start()
        vision.stop()
        vision.stop()
        self.assertEqual(sum("frames processed" in line for line in self.lines), 1)

    @unittest.skipUnless(cv2, "needs OpenCV (the Pi has it)")
    def test_colour_frames_are_greyed_as_the_clips_were(self):
        colour = np.repeat(self.frames[..., None], 3, axis=-1)  # B = G = R = the grey value
        _, p = self.run_vision(FakeCamera(colour, self.stamps))
        expected = HogModel(self.path).probs(self.frames[-1])
        for label in LABELS:
            self.assertAlmostEqual(p.probs[label], expected[label], places=12)


class Contract(VisionContract, unittest.TestCase):
    """RealVision with a made-up model on a real-time fake camera follows the rules
    every Vision follows (tests/test_vision_contract.py)."""

    def make_vision(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "model.npz"
        write_model(path)
        return RealVision(path, LiveCamera(clip_frames()[0]), say=lambda message: None)


if __name__ == "__main__":
    unittest.main()

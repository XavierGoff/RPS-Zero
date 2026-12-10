"""Checks for train_final.py on made-up clips (no data/raw needed). Laptop only.
Run from the repo root with the Anaconda Python:
    python -m unittest discover -s training
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import train_final as t
from vision.features import N_FEATURES, downsample, hog  # pi/ is on the path (train_final)
from vision.gesture import LABELS
from vision.real_vision import HogModel

SHOOT = 100.0
FPS = 60.0  # frames 17 ms apart: each 20 ms step has one within 10 ms


def write_clip(path, gap=None, cues=4, seed=0):
    """A made-up clip as tools/record_pi.py saves it: noise frames at FPS from SHOOT
    -0.1 s to +1.0 s; with gap=(a, b), none from SHOOT + a to SHOOT + b."""
    stamps = SHOOT - 0.1 + np.arange(int(1.1 * FPS)) / FPS
    if gap:
        stamps = stamps[(stamps < SHOOT + gap[0]) | (stamps > SHOOT + gap[1])]
    frames = np.random.default_rng(seed).integers(0, 256, (len(stamps), 240, 320), np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, frames=frames, timestamps=stamps, cue_times=SHOOT - 1.5 + 0.5 * np.arange(cues))
    return frames, stamps


class Load(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.raw = Path(folder.name)  # people p91, p92: not in data/label_corrections.csv

    def load(self, persons=None):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            X, y, used = t.load((0.2, 0.7), persons, raw=self.raw)
        return X, y, used, out.getvalue()

    def test_the_frame_nearest_each_20_ms_step(self):
        frames, stamps = write_clip(self.raw / "p91" / "paper_000.npz")
        X, y, used, _ = self.load()
        steps = SHOOT + np.round(np.arange(0.2, 0.7 + 1e-9, 0.02), 2)  # 26 of them
        self.assertEqual(X.shape, (26, N_FEATURES))
        for row, target in zip(X, steps):
            nearest = frames[np.argmin(np.abs(stamps - target))]
            np.testing.assert_allclose(row, hog(downsample(nearest)), rtol=1e-6)  # float32
        self.assertEqual((set(y), used), ({LABELS.index("paper")}, [("p91", "paper")]))

    def test_idle_is_none_and_bad_clips_are_skipped(self):
        write_clip(self.raw / "p91" / "idle_000.npz")
        write_clip(self.raw / "p91" / "rock_000.npz", cues=3)            # SHOOT never shown
        write_clip(self.raw / "p92" / "rock_001.npz", gap=(0.30, 0.34))  # no frame for 40 ms
        _, y, used, out = self.load()
        self.assertEqual((set(y), used), ({LABELS.index("none")}, [("p91", "none")]))
        self.assertIn("skipped p91/rock_000.npz: SHOOT was never shown", out)
        self.assertIn("skipped p92/rock_001.npz: no frame within 10 ms", out)

    def test_only_the_persons_asked_for(self):
        write_clip(self.raw / "p91" / "rock_000.npz")
        write_clip(self.raw / "p92" / "rock_000.npz")
        self.assertEqual(self.load(["p92"])[2], [("p92", "rock")])


class Export(unittest.TestCase):
    def test_the_pi_gets_scikit_learns_probabilities(self):
        rng = np.random.default_rng(4)
        X, y = rng.normal(size=(40, N_FEATURES)), np.repeat(np.arange(len(LABELS)), 10)
        scaler, lr = t.fit(X, y)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            used = [("p01", "rock"), ("p01", "paper"), ("p03", "none")]  # (person, label) per clip
            t.export(path, scaler, lr, (0.2, 0.7), used, "2026-12-04 09:00")
            m = HogModel(path)
            self.assertLess(t.export_error(path, scaler, lr, X), 1e-12)
        self.assertEqual((m.labels, m.window, m.persons, m.clips, m.date),
                         (list(LABELS), (0.2, 0.7), ["p01", "p03"], [2, 1], "2026-12-04 09:00"))
        np.testing.assert_allclose(m.predict(X), lr.predict_proba(scaler.transform(X)),
                                   rtol=0, atol=1e-12)

    def test_every_class_is_needed(self):
        X, y = np.random.default_rng(5).normal(size=(30, 8)), np.repeat([0, 1, 2], 10)
        with self.assertRaisesRegex(ValueError, "none for: none"):
            t.fit(X, y)


if __name__ == "__main__":
    unittest.main()

"""vision/features.py: the camera features are the ones the model was trained on.

downsample() gives exactly the numbers of training/baseline_lopo.py's downsample,
and hog() those of scikit-image's hog to within 1e-4, on recorded frames from
data/raw. The scikit-image checks need scikit-image (the laptop's Anaconda Python
has it, the Pi doesn't), and the recorded frames need data/raw (not in git): each
check is skipped without them.

Run from pi/:  python -m unittest tests.test_features -v
"""

import functools
import unittest
from pathlib import Path

import numpy as np

from vision.features import N_FEATURES, downsample, hog

try:
    from skimage.feature import hog as skimage_hog
except ImportError:
    skimage_hog = None

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
TOLERANCE = 1e-4


@functools.lru_cache
def recorded_frames():
    """24 frames from data/raw: 6 from SHOOT -0.5 s to +0.9 s in each of 4 clips
    spread over the people and labels. Empty without data/raw."""
    clips = sorted(RAW.glob("p*/*.npz"))
    frames = []
    for path in clips[::max(1, len(clips) // 4)][:4]:
        with np.load(path) as z:
            stamps, shoot = z["timestamps"], z["cue_times"][-1]
            picks = np.searchsorted(stamps, shoot + np.linspace(-0.5, 0.9, 6)).clip(0, len(stamps) - 1)
            frames += list(z["frames"][picks])
    return frames


class Downsample(unittest.TestCase):
    def test_the_numbers_training_used(self):
        made_up = np.random.default_rng(0).integers(0, 256, (240, 320), dtype=np.uint8)
        for frame in [made_up, *recorded_frames()]:
            small = downsample(frame)
            # training/baseline_lopo.py's downsample:
            np.testing.assert_array_equal(small, frame.reshape(120, 2, 160, 2).mean(axis=(1, 3)))
            self.assertEqual(small.dtype, np.float64)

    def test_refuses_another_size(self):
        with self.assertRaisesRegex(ValueError, "240x320"):
            downsample(np.zeros((480, 640), np.uint8))


class Hog(unittest.TestCase):
    def test_length_and_a_flat_image(self):
        x = hog(np.full((120, 160), 80.0))
        self.assertEqual(x.shape, (N_FEATURES,))
        self.assertFalse(x.any())  # no edges anywhere: all 0, not NaN

    @unittest.skipUnless(skimage_hog, "needs scikit-image (the laptop's Anaconda Python)")
    def test_matches_scikit_image_on_recorded_frames(self):
        frames = recorded_frames()
        if not frames:
            self.skipTest(f"no recorded clips in {RAW}")
        for frame in frames:
            self.assert_matches(downsample(frame))

    @unittest.skipUnless(skimage_hog, "needs scikit-image (the laptop's Anaconda Python)")
    def test_matches_scikit_image_on_made_up_images(self):
        rng = np.random.default_rng(1)
        for image in (rng.random((120, 160)) * 255,             # any value
                      rng.integers(0, 1021, (120, 160)) / 4,    # quarter steps, as downsampled
                      np.tile(np.arange(160.0)[::-1], (120, 1))):  # all pointing left: 180 degrees
            self.assert_matches(image)

    def assert_matches(self, small):
        ours = hog(small)
        theirs = skimage_hog(small, orientations=9, pixels_per_cell=(10, 10),
                             cells_per_block=(2, 2))  # as training/baseline_lopo.py calls it
        self.assertEqual(ours.shape, theirs.shape)
        self.assertLessEqual(np.abs(ours - theirs).max(), TOLERANCE)


if __name__ == "__main__":
    unittest.main()

"""Checks for vision_v2_lopo.py on made-up data (no clips needed). Laptop only.
Run from the repo root with the Anaconda Python:
    python -m unittest discover -s training
"""

import unittest

import numpy as np

import baseline_lopo as b
import vision_v2_lopo as v
from test_baseline_lopo import PERSONS, Y, made_up_features


def made_up_frames(seed=0):
    """One clip's frames at EXT_TIMES: a bright square that moves, plus noise."""
    rng = np.random.default_rng(seed)
    frames = rng.normal(40, 5, size=(len(v.EXT_TIMES), 120, 160))
    for i in range(len(frames)):
        frames[i, 30:70, 20 + i:60 + i] += 120
    return frames


class Grids(unittest.TestCase):
    def test_extended_times(self):
        self.assertTrue(np.array_equal(v.EXT_TIMES[v.FIRST:], b.TIMES))
        self.assertEqual((v.EXT_TIMES[0], v.EXT_TIMES[v.REF]), (-0.58, -0.5))

    def test_equalisation_uses_the_frames_before_shoot(self):
        before = v.EXT_TIMES[v.BEFORE_SHOOT]
        self.assertEqual((before[0], before[-1], len(before)), (-0.5, -0.02, 25))


class Normalisation(unittest.TestCase):
    def test_hog_cannot_see_a_gain_change(self):
        """Why a) isn't a linear rescale: HOG gives the same vector either way."""
        frame = made_up_frames()[0]
        np.testing.assert_allclose(b.hog_features(3 * frame + 20), b.hog_features(frame), atol=1e-6)

    def test_equalisation_undoes_gain_and_offset(self):
        frames = made_up_frames()
        out = v.equalise(frames[5:], frames[:5])
        np.testing.assert_array_equal(v.equalise(3 * frames[5:] + 20, 3 * frames[:5] + 20), out)
        self.assertTrue(0 <= out.min() and out.max() <= 1)

    def test_equalisation_is_monotonic(self):
        frames = made_up_frames()
        values = np.linspace(0, 255, 50)
        self.assertTrue(np.all(np.diff(v.equalise(values, frames[:3])) >= 0))


class VariantFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = made_up_frames()
        cls.f = v.variant_features(cls.frames)

    def test_shapes(self):
        n = b.hog_features(self.frames[0]).size
        for variant in ("baseline", "norm", "diff"):
            self.assertEqual(self.f[variant].shape, (len(b.TIMES), n))
        self.assertEqual(self.f["stack"].shape, (len(b.TIMES), 3 * n))

    def test_baseline_is_the_hog_of_each_frame(self):
        np.testing.assert_allclose(self.f["baseline"][10],
                                   b.hog_features(self.frames[v.FIRST + 10]), rtol=1e-6)

    def test_diff_is_zero_at_the_reference_frame(self):
        self.assertEqual(np.abs(self.f["diff"][0]).max(), 0)  # TIMES[0] = SHOOT -0.5 s
        self.assertGreater(np.abs(self.f["diff"][10]).max(), 0)

    def test_stack_is_diff_80_40_and_0_ms_back(self):
        n = self.f["diff"].shape[1]
        diff = v.hog_all(self.frames - self.frames[v.REF])
        j = 30
        for part, lag in enumerate(v.LAGS):
            np.testing.assert_array_equal(self.f["stack"][j, part * n:(part + 1) * n],
                                          diff[v.FIRST + j - lag])
        self.assertEqual(v.LAGS, (4, 2, 0))  # 20 ms steps

    def test_only_past_frames_are_used(self):
        """Changing the last frame changes only the last time step."""
        frames = self.frames.copy()
        frames[-1] += 50 * np.random.default_rng(3).random(frames[-1].shape)
        f = v.variant_features(frames)
        for variant in v.VARIANTS:
            np.testing.assert_array_equal(f[variant][:-1], self.f[variant][:-1])
            self.assertFalse(np.array_equal(f[variant][-1], self.f[variant][-1]))


class LearningCurve(unittest.TestCase):
    def test_every_combination_of_the_other_people(self):
        people = ["p1", "p2", "p3", "p4"]
        for test_person in people:
            sets = v.training_sets(people, test_person)
            self.assertEqual([k for k, _ in sets], [1, 1, 1, 2, 2, 2, 3])
            self.assertEqual(len({s for _, s in sets}), 7)
            self.assertTrue(all(test_person not in s for _, s in sets))

    def test_all_other_people_is_the_baseline(self):
        X = made_up_features(class_signal=0.3)
        window = (0.2, 0.7)
        rows = [r for r in v.learning_curve(X, Y, PERSONS, windows=[window]) if r["k"] == 3]
        answer3 = b.clip_answers(b.lopo(X, Y, PERSONS, window), window)[2]
        throw = Y < b.N_THROWS
        self.assertEqual(sum(r["right"] for r in rows), int(np.sum(answer3[throw] == Y[throw])))

    def test_a_training_set_without_a_class_is_refused(self):
        X = made_up_features(class_signal=1.0)
        train = (PERSONS == "p1") & (Y != 3)
        with self.assertRaises(ValueError):
            b.fit_predict(X, Y, train, PERSONS == "p2", (0.2, 0.7))


class PairedBootstrap(unittest.TestCase):
    def test_known_cases(self):
        right = np.array([1, 0, 1, 1, 0, 1], float)
        self.assertEqual(v.paired_bootstrap(right, right), (0.0, 0.0))
        self.assertEqual(v.paired_bootstrap(np.ones(6), np.zeros(6)), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()

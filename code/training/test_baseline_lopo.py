"""Checks for baseline_lopo.py on made-up data (no clips needed). Laptop only.
Run from the repo root with the Anaconda Python:
    python -m unittest discover -s training
"""

import unittest

import numpy as np

import baseline_lopo as b

PERSONS = np.repeat(["p1", "p2", "p3", "p4"], 8)  # 4 people x 8 clips
Y = np.tile(np.arange(4), 8)                      # 2 clips of each class per person


def made_up_features(class_signal, seed=1):
    """X[clip, time, feature]: each class's own pattern times class_signal, plus noise."""
    rng = np.random.default_rng(seed)
    patterns = rng.normal(size=(4, 20))
    noise = rng.normal(scale=0.5, size=(len(Y), len(b.TIMES), 20))
    return (class_signal * patterns[Y][:, None, :] + noise).astype(np.float32)


def accuracy(probs, window=(0.2, 0.7)):
    return np.mean(b.clip_answers(probs, window)[1] == Y)


class Alignment(unittest.TestCase):
    def test_the_nearest_frame_to_each_time(self):
        stamps = 100 + np.arange(441) / 147.0  # 147 fps
        shoot = stamps[295] + 0.003
        idx = b.frames_nearest(stamps, shoot)
        for i, t in zip(idx, shoot + b.TIMES):
            self.assertEqual(i, np.argmin(np.abs(stamps - t)))


class Windows(unittest.TestCase):
    def test_both_ends_are_included(self):
        inside = b.in_window((0.2, 0.7))
        self.assertEqual((b.TIMES[inside][0], b.TIMES[inside][-1]), (0.2, 0.7))
        self.assertEqual(inside.sum(), 26)  # every 20 ms

    def test_the_three_windows(self):
        self.assertEqual(b.WINDOWS, ((0.2, 0.7), (0.4, 0.9), (0.6, 0.9)))


class ClipAnswers(unittest.TestCase):
    def test_three_class_ignores_idle(self):
        probs = np.tile([0.3, 0.1, 0.1, 0.5], (1, len(b.TIMES), 1))
        _, answer4, answer3 = b.clip_answers(probs, (0.2, 0.7))
        self.assertEqual((b.LABELS[answer4[0]], b.LABELS[answer3[0]]), ("idle", "rock"))

    def test_only_the_window_counts(self):
        probs = np.tile([0.0, 0.9, 0.1, 0.0], (1, len(b.TIMES), 1))  # paper outside...
        probs[0, b.in_window((0.4, 0.9))] = [0.1, 0.2, 0.6, 0.1]      # ...scissors inside
        self.assertEqual(b.LABELS[b.clip_answers(probs, (0.4, 0.9))[1][0]], "scissors")


class Wilson(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(b.wilson(0, 10)[0], 0.0)
        self.assertAlmostEqual(b.wilson(10, 10)[1], 1.0)
        lo, hi = b.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.237, places=3)
        self.assertAlmostEqual(hi, 0.763, places=3)


class LeaveOnePersonOut(unittest.TestCase):
    def test_learns_classes_that_are_there(self):
        probs = b.lopo(made_up_features(class_signal=1.0), Y, PERSONS, (0.2, 0.7))
        self.assertGreaterEqual(accuracy(probs), 0.9)

    def test_a_test_person_is_never_trained_on(self):
        """Each clip gets its own random features, with nothing about its class in
        them. A model that had seen the test clips would memorise them (~100%);
        one that hasn't can only guess (~25%)."""
        rng = np.random.default_rng(2)
        X = np.repeat(rng.normal(size=(len(Y), 1, 20)), len(b.TIMES), axis=1).astype(np.float32)
        self.assertLess(accuracy(b.lopo(X, Y, PERSONS, (0.2, 0.7))), 0.6)

    def test_shuffled_labels_score_chance(self):
        X = made_up_features(class_signal=1.0)
        probs = b.lopo(X, Y, PERSONS, (0.2, 0.7), rng=np.random.default_rng(0))
        self.assertLess(accuracy(probs), 0.6)


if __name__ == "__main__":
    unittest.main()

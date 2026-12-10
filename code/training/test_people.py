"""Checks for people.py and the two loaders' choice of people (--persons, --prefix),
on made-up clips (no data/raw needed). Laptop only. Run from the repo root with
the Anaconda Python:
    python -m unittest discover -s training
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import baseline_lopo as b
import people
import train_final as t
from test_train_final import write_clip


def raw_folder(test, names, real=False):
    """A data/raw-like folder holding these person/label_n.npz clips: made-up real ones
    (real=True), or empty files where only the names count."""
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)
    raw = Path(folder.name)
    for seed, name in enumerate(names):
        path = raw / name
        if real:
            write_clip(path, seed=seed)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, nothing=np.zeros(1))
    return raw


MIXED = ["p01/rock_000.npz", "p02/paper_000.npz", "g01/rock_000.npz", "g02/idle_000.npz",
         "g02/rock_001.npz"]


class Choose(unittest.TestCase):
    def setUp(self):
        self.raw = raw_folder(self, MIXED)

    def test_two_kinds_are_not_mixed_unless_asked(self):
        with self.assertRaisesRegex(ValueError, "choose with --prefix g or --prefix p"):
            people.choose(self.raw)

    def test_prefix(self):
        self.assertEqual(people.choose(self.raw, prefix="g"), ["g01", "g02"])
        self.assertEqual(people.choose(self.raw, prefix="p"), ["p01", "p02"])

    def test_persons_a_comma_list_which_may_mix_when_asked(self):
        self.assertEqual(people.choose(self.raw, persons="g02, p01"), ["g02", "p01"])

    def test_nobody_fits(self):
        with self.assertRaisesRegex(ValueError, r"g09 \(there are: g01, g02, p01, p02\)"):
            people.choose(self.raw, persons="g01,g09")
        with self.assertRaisesRegex(ValueError, "starting with 'x'"):
            people.choose(self.raw, prefix="x")
        with self.assertRaisesRegex(ValueError, "not both"):
            people.choose(self.raw, persons="g01", prefix="g")

    def test_one_kind_needs_no_choice(self):
        self.assertEqual(people.choose(raw_folder(self, MIXED[2:])), ["g01", "g02"])


class Table(unittest.TestCase):
    def test_clips_per_person_and_label(self):
        lines = people.table([("g01", "rock"), ("g01", "rock"), ("g02", "paper")],
                             ["rock", "paper"])
        self.assertEqual([line.split() for line in lines],
                         [["person", "rock", "paper", "all"], ["g01", "2", "0", "2"],
                          ["g02", "0", "1", "1"], ["all", "2", "1", "3"]])


class Loaders(unittest.TestCase):
    def setUp(self):
        self.raw = raw_folder(self, ["p01/rock_000.npz", "g01/rock_000.npz",
                                     "g01/paper_000.npz", "g02/scissors_000.npz"], real=True)

    def baseline(self, persons=None):
        clips, _ = b.load_clips(raw=self.raw, corrections={}, times=np.array([0.2]),
                                features=lambda frames: np.zeros((len(frames), 1)),
                                persons=persons)
        return sorted((person, label) for person, label, _, _ in clips)

    def final(self, persons=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return sorted(t.load((0.2, 0.7), persons, raw=self.raw)[2])

    def test_only_the_people_chosen(self):
        self.assertEqual(self.baseline(["g01", "g02"]),
                         [("g01", "paper"), ("g01", "rock"), ("g02", "scissors")])
        self.assertEqual(self.final(["g01"]), [("g01", "paper"), ("g01", "rock")])
        self.assertEqual(self.final(["p01"]), [("p01", "rock")])

    def test_never_mixed_by_default(self):
        for load in (self.baseline, self.final):
            with self.subTest(load=load.__name__), \
                    self.assertRaisesRegex(ValueError, "not mixed unless asked"):
                load()


if __name__ == "__main__":
    unittest.main()

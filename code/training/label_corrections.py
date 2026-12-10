"""Label corrections, applied whenever clips are loaded. Laptop only, standard library.

A clip's label comes from its file name (data/raw/<person>/<label>_<n>.npz) unless
data/label_corrections.csv corrects it. The raw clips are never renamed or edited.
CSV columns: file (person/name.npz), old_label, new_label, reason.
"""

import csv
from pathlib import Path

CORRECTIONS = Path(__file__).resolve().parent.parent / "data" / "label_corrections.csv"
VALID = ("rock", "paper", "scissors", "idle")


def name_label(path):
    """The label in a clip's file name: rock_003.npz -> rock."""
    return Path(path).stem.rsplit("_", 1)[0]


def load_corrections(path=CORRECTIONS):
    """{"p02/rock_000.npz": "scissors", ...}; empty if there is no corrections file.
    Refuses a row whose old_label isn't the file name's or whose new_label isn't valid."""
    corrections = {}
    if not Path(path).exists():
        return corrections
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            file, old, new = row["file"].strip().replace("\\", "/"), row["old_label"], row["new_label"]
            if old != name_label(file):
                raise ValueError(f"{path}: {file} has old_label {old!r}, its file name says "
                                 f"{name_label(file)!r}")
            if new not in VALID:
                raise ValueError(f"{path}: {file} has new_label {new!r}, not one of {VALID}")
            corrections[file] = new
    return corrections


def clip_label(path, corrections):
    """A clip's label: from its file name, unless corrected."""
    path = Path(path)
    return corrections.get(f"{path.parent.name}/{path.name}", name_label(path))

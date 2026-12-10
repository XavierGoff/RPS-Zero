"""Train the camera model the Pi runs, on the recorded clips, and export it.

Laptop only (scikit-learn). Run from the repo root with the Anaconda Python:
    python training/train_final.py --prefix g           # the glove clips (g01, g02, ...)
    python training/train_final.py --persons g01,g03    # only these people's clips
    python training/train_final.py --window 0.4 0.9     # other frames after SHOOT
Bare-hand (p..) and glove (g..) clips are never mixed unless asked (people.py):
with neither --prefix nor --persons it takes everyone only if they are one kind.

The recipe baseline_lopo.py scored leave-one-person-out, trained on everyone, so
its scores are the estimate for a new person:
  - a clip's label is its file name's (idle is the game's "none"), unless
    data/label_corrections.csv corrects it
  - from each clip, the frame nearest each 20 ms step from SHOOT + window[0] to
    SHOOT + window[1] (default +0.2 to +0.7 s); a clip that never showed SHOOT,
    or has no frame within 10 ms of one of those times, is skipped
  - features from pi/vision/features.py: the numbers the Pi computes
  - standardise, then logistic regression (C = 1) over rock, paper, scissors, none

Writes pi/vision/model_hog_lr.npz (--out to change): the scaler's mean and scale,
the coefficients and intercepts, the labels in their order, the window, the
persons and their clip counts, and the date. It then reloads the file as the Pi
does and checks it gives scikit-learn's probabilities. *.npz is gitignored:
copy the file to pi/vision/ on the Pi.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    sys.exit(f"{e}. Run this with the Anaconda Python, or: pip install -r training/requirements.txt")

import people
from label_corrections import clip_label, load_corrections

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
sys.path.insert(0, str(REPO / "pi"))
from vision.features import downsample, hog  # noqa: E402
from vision.gesture import LABELS  # noqa: E402  rock, paper, scissors, none
from vision.real_vision import MODEL_PATH, HogModel, save_model  # noqa: E402

C = 1.0            # as baseline_lopo.py: fixed, not tuned
STEP_S = 0.02      # one frame per 20 ms step...
MAX_GAP_S = 0.01   # ...each within 10 ms of its step


def load(window, persons=None, raw=RAW):
    """The training frames of persons' clips (default: everyone, if they are all one
    kind; see people.choose): X (one HOG vector per row), y (the index in LABELS of
    each row's label) and the clips used, as (person, label) pairs."""
    corrections = load_corrections()
    persons = people.choose(raw) if persons is None else persons
    times = np.round(np.arange(window[0], window[1] + 1e-9, STEP_S), 3)
    X, y, used = [], [], []
    for path in sorted(path for person in persons for path in (raw / person).glob("*.npz")):
        person, label = path.parent.name, clip_label(path, corrections)
        label = "none" if label == "idle" else label
        if label not in LABELS:
            continue
        with np.load(path, allow_pickle=False) as z:
            stamps, cues = z["timestamps"], z["cue_times"]
            if len(cues) < 4:
                print(f"  skipped {person}/{path.name}: SHOOT was never shown")
                continue
            targets = cues[3] + times
            nearest = np.abs(stamps[None, :] - targets[:, None]).argmin(axis=1)
            if np.abs(stamps[nearest] - targets).max() > MAX_GAP_S:
                print(f"  skipped {person}/{path.name}: no frame within 10 ms of SHOOT + t "
                      "for some t")
                continue
            frames = z["frames"]
            X += [hog(downsample(frames[i])) for i in nearest]
        y += [LABELS.index(label)] * len(nearest)
        used.append((person, label))
    return np.array(X, dtype=np.float32), np.array(y), used


def fit(X, y):
    """Standardise, then logistic regression, on the training frames."""
    if len(set(y)) != len(LABELS):
        missing = [label for i, label in enumerate(LABELS) if i not in set(y)]
        raise ValueError(f"every class needs training clips; none for: {', '.join(missing)}")
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, max_iter=3000).fit(scaler.transform(X), y)
    return scaler, lr


def export(path, scaler, lr, window, used, date):
    """Write the model file for the Pi (vision/real_vision.save_model)."""
    persons = sorted({person for person, _ in used})
    clips = [sum(p == person for p, _ in used) for person in persons]
    save_model(path, scaler.mean_, scaler.scale_, lr.coef_, lr.intercept_,
               [LABELS[c] for c in lr.classes_], window, persons, clips, date)


def export_error(path, scaler, lr, X):
    """The largest difference between the exported model's probabilities, computed as
    the Pi does (vision/real_vision.HogModel), and scikit-learn's, over the rows of X."""
    X = X.astype(np.float64)
    return float(np.abs(HogModel(path).predict(X) - lr.predict_proba(scaler.transform(X))).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    people.add_arguments(ap)
    ap.add_argument("--window", nargs=2, type=float, default=[0.2, 0.7], metavar=("FROM", "TO"),
                    help="train on the frames this many s after SHOOT (default: 0.2 0.7)")
    ap.add_argument("--out", type=Path, default=MODEL_PATH,
                    help=f"where to write the model (default: {MODEL_PATH.relative_to(REPO)})")
    args = ap.parse_args()
    window = tuple(args.window)
    if window[0] >= window[1]:
        ap.error("--window FROM must be before TO")
    if args.out.suffix != ".npz":
        ap.error("--out must end in .npz")
    try:
        chosen = people.choose(RAW, args.persons, args.prefix)
    except ValueError as e:
        ap.error(str(e))

    print(f"Loading {RAW.relative_to(REPO)} ({', '.join(chosen)}; window SHOOT "
          f"+{window[0]:.2f} to +{window[1]:.2f} s)...")
    X, y, used = load(window, chosen)
    if not used:
        sys.exit("no clips to train on")
    print("Clips loaded, per person and label:\n" + "\n".join(people.table(used, LABELS)))
    per_clip = len(y) // len(used)
    print(f"Training frames per class ({per_clip} per clip): "
          + ", ".join(f"{label} {np.sum(y == i)}" for i, label in enumerate(LABELS))
          + f"; {len(y)} in all")

    print(f"Fitting standardise + logistic regression (C = {C:g}) on {X.shape[1]} features...")
    try:
        scaler, lr = fit(X, y)
    except ValueError as e:
        sys.exit(str(e))
    date = f"{datetime.now():%Y-%m-%d %H:%M}"
    export(args.out, scaler, lr, window, used, date)
    error = export_error(args.out, scaler, lr, X[::max(1, len(X) // 200)])  # ~200, all clips
    if error > 1e-9:
        sys.exit(f"{args.out}: the Pi's numpy inference differs from scikit-learn by {error:.2g}")
    out = args.out.resolve()
    shown = out.relative_to(REPO) if REPO in out.parents else out
    print(f"Wrote {shown} ({out.stat().st_size / 1024:.0f} KB), trained {date}. Reloaded as the "
          f"Pi does: max difference from scikit-learn's probabilities {error:.1g}.")
    print("Copy it to pi/vision/ on the Pi (*.npz is gitignored).")


if __name__ == "__main__":
    main()

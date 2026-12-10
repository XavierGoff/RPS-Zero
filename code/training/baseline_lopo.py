"""Vision baseline: can simple features tell rock / paper / scissors / idle apart
on a person the model has never seen? Leave-one-person-out (LOPO) evaluation.

Laptop only: nothing here goes to the Pi. Run from the repo root with the
Anaconda Python (it has numpy, scikit-image, scikit-learn and matplotlib; see
training/requirements.txt):
    python training/baseline_lopo.py              # everyone, if they are all one kind
    python training/baseline_lopo.py --prefix g   # the glove clips (g01, g02, ...)
    python training/baseline_lopo.py --persons p01,p02,p03,p05
Bare-hand (p..) and glove (g..) clips are never mixed unless asked (people.py).

Everything below was fixed before any result was seen:
  1. Each data/raw/<person>/<label>_<n>.npz is one recorded round. It is lined up
     on its SHOOT cue: the frame nearest each 20 ms step from SHOOT -0.5 s to
     +0.9 s, averaged down from 320x240 to 160x120. Its label is the file name's,
     unless data/label_corrections.csv corrects it (added 2026-11-19; the clips
     are never renamed).
  2. Each frame becomes a HOG vector: the edge directions in 10x10-pixel cells,
     i.e. the outline of the hand, less sensitive to lighting than raw pixels.
  3. LOPO: train on 3 people, test on the 4th, all 4 ways. The classifier is
     standardise + logistic regression (C=1) with 4 classes: rock, paper,
     scissors and idle (the game's "none").
  4. It trains on the frames inside a window after SHOOT, where the throw should
     have landed. Landing isn't marked, so three windows are all reported:
     +0.2-0.7, +0.4-0.9 and +0.6-0.9 s. None was tuned on test people.
  5. Each test clip gets one answer: its frame probabilities averaged over the
     same window. Reported: 4-class accuracy on all clips, and 3-class accuracy
     on the throw clips (the most likely of rock/paper/scissors, idle ignored),
     which is what decides whether the hand wins; and confusion matrices.
  6. Accuracy over time: at each 20 ms step, the share of test clips whose frame
     there is classified right, per test person and overall.
  7. Leak check: the same with the training labels shuffled should score chance.

Output: printed, and saved in results/vision_baseline_<date>/: summary.txt (the
printout), predictions.csv (every clip's answer), accuracy_over_time.csv, and
accuracy_over_time_<window>.png for each window.
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # draw straight to files, no window
    import matplotlib.pyplot as plt
    import skimage
    import sklearn
    from skimage.feature import hog
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    sys.exit(f"{e}. Run this with the Anaconda Python, or: pip install -r training/requirements.txt")

import people
from label_corrections import CORRECTIONS, clip_label, load_corrections

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
RESULTS = REPO / "results"

LABELS = ("rock", "paper", "scissors", "idle")  # the 4 classes, in this order; idle = "none"
N_THROWS = 3                                    # the first 3 labels are the throws
TIMES = np.round(np.arange(-0.5, 0.9 + 1e-9, 0.02), 2)  # frame times, s after the SHOOT cue
WINDOWS = ((0.2, 0.7), (0.4, 0.9), (0.6, 0.9))  # fixed in advance; none tuned on test people
C = 1.0            # logistic regression: how little it is held back (fixed, not tuned)
N_SHUFFLES = 3     # leak check: shuffle the training labels this many times
SEED = 0
COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # one per test person, in order

NOT_TUNED = ("None of the three windows was tuned on test people: all three were fixed in "
             "advance, and all are reported.")
DELAY_NOTE = ("The SHOOT cue time is when record_pi.py sent the cue to the screen over "
              "Raspberry Pi Connect. The display delay was never measured, so every 'ms after "
              "SHOOT' here may be shifted: the player saw the cue later than t = 0.")


# --- Data -------------------------------------------------------------------------------

def frames_nearest(timestamps, shoot, times=TIMES):
    """The index of the frame nearest to each SHOOT + t."""
    targets = shoot + times
    after = np.clip(np.searchsorted(timestamps, targets), 1, len(timestamps) - 1)
    before_is_closer = targets - timestamps[after - 1] < timestamps[after] - targets
    return after - before_is_closer


def downsample(frame):
    """One 240x320 greyscale frame -> 120x160, each 2x2 block averaged."""
    return frame.reshape(120, 2, 160, 2).mean(axis=(1, 3))


def hog_features(small):
    """One 120x160 image -> its HOG vector."""
    return hog(small, orientations=9, pixels_per_cell=(10, 10), cells_per_block=(2, 2))


def frame_features(frame):
    """One 240x320 greyscale frame -> its HOG vector."""
    return hog_features(downsample(frame))


def hog_frames(small_frames):
    """One clip's 120x160 frames -> X[time], the HOG vector of each (the baseline)."""
    return np.stack([hog_features(f) for f in small_frames]).astype(np.float32)


def load_clips(raw=RAW, corrections=None, times=TIMES, features=hog_frames, persons=None):
    """The clips of persons in data/raw (default: everyone, if they are all one kind;
    see people.choose), with data/label_corrections.csv applied (unless `corrections`
    is given). Returns (clips, X): clips is a list of (person, label, index, file
    name); X[clip] is `features` of the clip's frames nearest SHOOT + `times`, each
    averaged down to 120x160. By default X[clip, time] is the HOG vector at TIMES[time]."""
    corrections = load_corrections() if corrections is None else corrections
    persons = people.choose(raw) if persons is None else persons
    clips, X = [], []
    for path in sorted(path for person in persons for path in (raw / person).glob("*.npz")):
        label, index = clip_label(path, corrections), path.stem.rsplit("_", 1)[1]
        if label not in LABELS:
            continue
        z = np.load(path, allow_pickle=False)
        stamps, cues = z["timestamps"], z["cue_times"]
        if len(cues) < 4:
            print(f"  skipped {path.name}: the SHOOT cue was never shown")
            continue
        shoot = cues[3]
        idx = frames_nearest(stamps, shoot, times)
        if np.abs(stamps[idx] - (shoot + times)).max() > 0.01:
            print(f"  skipped {path.name}: no frame within 10 ms of some SHOOT + t")
            continue
        frames = z["frames"]
        X.append(features(np.stack([downsample(frames[i]) for i in idx])))
        clips.append((path.parent.name, label, int(index), path.name))
    return clips, np.stack(X)


# --- Leave one person out ----------------------------------------------------------------

def in_window(window):
    """Which of TIMES fall inside the window (both ends included)."""
    return (TIMES >= window[0] - 1e-9) & (TIMES <= window[1] + 1e-9)


def fit_predict(X, y, train, test, window, rng=None):
    """Train on the frames inside `window` of the clips in `train` (a boolean mask),
    then return probs[clip, time, class] for the clips in `test`. With rng, the
    training labels are shuffled (clip by clip) first: the leak check."""
    inside = in_window(window)
    _, n_times, n_features = X.shape
    train_labels = y[train] if rng is None else rng.permutation(y[train])
    if len(set(train_labels)) != len(LABELS):
        raise ValueError("every class must be in the training clips")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    model.fit(X[train][:, inside].reshape(-1, n_features),
              np.repeat(train_labels, inside.sum()))  # every frame keeps its clip's label
    return model.predict_proba(X[test].reshape(-1, n_features)).reshape(
        test.sum(), n_times, len(LABELS))


def lopo(X, y, persons, window, rng=None):
    """Train on the other people's frames inside `window`, test on each person in
    turn. Returns probs[clip, time, class] for every clip, each from the model that
    never saw its person. With rng, the training labels are shuffled (clip by
    clip) first: the leak check."""
    probs = np.zeros((X.shape[0], X.shape[1], len(LABELS)))
    for person in sorted(set(persons)):
        test = persons == person
        probs[test] = fit_predict(X, y, ~test, test, window, rng)
    return probs


def clip_answers(probs, window):
    """Each clip's probabilities averaged over the window, its 4-class answer, and
    its 3-class answer (the most likely throw, idle ignored)."""
    p = probs[:, in_window(window)].mean(axis=1)
    return p, p.argmax(axis=1), p[:, :N_THROWS].argmax(axis=1)


def wilson(k, n, z=1.96):
    """The 95% confidence interval of k right out of n (Wilson score interval)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)  # clamp float rounding (-1e-17)


# --- Output -----------------------------------------------------------------------------

def score(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} (95% CI {lo:.0%}-{hi:.0%})" if n else "-"


def confusion_lines(y_true, y_pred, names):
    """A confusion matrix as text: rows are the true label, columns the answer."""
    lines = [f"    {'true \\ answer':<16} " + "".join(f"{name:>10}" for name in names)]
    for i, name in enumerate(names):
        row = [int(np.sum((y_true == i) & (y_pred == j))) for j in range(len(names))]
        lines.append(f"    {name:<16} " + "".join(f"{v:>10}" for v in row))
    return lines


def window_name(window):
    return f"+{window[0]:.1f}-{window[1]:.1f} s"


def report_window(window, probs, shuffled, y, persons):
    """The printed results for one window."""
    _, answer4, answer3 = clip_answers(probs, window)
    throw = y < N_THROWS
    lines = [f"WINDOW {window_name(window)} after SHOOT (trained on these frames; "
             f"each test clip's answer averages them)",
             f"  4-class, all {len(y)} clips (chance 25%):      "
             + score(int(np.sum(answer4 == y)), len(y)),
             f"  3-class, the {throw.sum()} throw clips (chance 33%): "
             + score(int(np.sum(answer3[throw] == y[throw])), int(throw.sum())),
             f"  throw clips the 4-class answer calls idle: "
             f"{int(np.sum(answer4[throw] == N_THROWS))}/{throw.sum()}",
             "  per test person (trained on the other three):"]
    for person in sorted(set(persons)):
        mine = persons == person
        mine_throw = mine & throw
        lines.append(f"    {person}   4-class {int(np.sum(answer4[mine] == y[mine])):>2}/{mine.sum()}"
                     f" = {np.mean(answer4[mine] == y[mine]):4.0%}    3-class "
                     f"{int(np.sum(answer3[mine_throw] == y[mine_throw])):>2}/{mine_throw.sum()}"
                     f" = {np.mean(answer3[mine_throw] == y[mine_throw]):4.0%}")
    lines.append("  confusion, 4-class (all clips):")
    lines += confusion_lines(y, answer4, LABELS)
    lines.append("  confusion, 3-class (throw clips, idle ignored):")
    lines += confusion_lines(y[throw], answer3[throw], LABELS[:N_THROWS])
    acc4 = [np.mean(clip_answers(p, window)[1] == y) for p in shuffled]
    acc3 = [np.mean(clip_answers(p, window)[2][throw] == y[throw]) for p in shuffled]
    lines.append(f"  leak check, training labels shuffled ({len(shuffled)} times): "
                 f"4-class {np.mean(acc4):.0%}, 3-class {np.mean(acc3):.0%} "
                 f"(should be near 25% and 33%)")
    return lines


def over_time(probs, y):
    """right4[clip, time]: the frame's 4-class answer is right; right3: its 3-class
    answer is right (only meaningful for throw clips)."""
    return probs.argmax(axis=2) == y[:, None], probs[:, :, :N_THROWS].argmax(axis=2) == y[:, None]


def plot_over_time(window, probs, y, persons, path):
    """Accuracy at each moment, per test person and overall, 4-class and 3-class."""
    right4, right3 = over_time(probs, y)
    throw = y < N_THROWS
    t_ms = TIMES * 1000
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True)
    panels = ((axes[0], right4, np.ones(len(y), bool), 0.25, "4-class, all clips"),
              (axes[1], right3, throw, 1 / 3, "3-class, throw clips only (idle ignored)"))
    for ax, right, rows, chance, title in panels:
        ax.axvspan(window[0] * 1000, window[1] * 1000, color="#888888", alpha=0.12,
                   label="training window")
        ax.axhline(chance * 100, color="#888888", ls=":", lw=1)
        ax.text(t_ms[0], chance * 100 + 1.5, f"chance {chance:.0%}", fontsize=8, color="#555555")
        ax.axvline(0, color="#c0392b", ls="--", lw=1.5, label="SHOOT cue (sent to screen)")
        for person, colour in zip(sorted(set(persons)), COLOURS):
            sel = rows & (persons == person)
            ax.plot(t_ms, right[sel].mean(axis=0) * 100, color=colour, lw=1.5,
                    label=f"test person {person} ({sel.sum()} clips)")
        ax.plot(t_ms, right[rows].mean(axis=0) * 100, color="#222222", lw=2.8,
                label=f"all ({rows.sum()} clips)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("ms after the SHOOT cue (display delay unmeasured: may be shifted)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("% of test clips classified right")
    axes[1].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle(f"Leave one person out: HOG + logistic regression trained on "
                 f"{window_name(window)} after SHOOT (fixed in advance, not tuned on test people)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def python_line():
    """Which Python and libraries ran this (the home folder shortened to ~)."""
    exe = str(Path(sys.executable))
    home = str(Path.home())
    if exe.lower().startswith(home.lower()):
        exe = "~" + exe[len(home):]
    conda = (Path(sys.prefix) / "conda-meta").exists()
    return (f"Python {sys.version.split()[0]} at {exe}"
            f"{' (Anaconda/conda)' if conda else ''}; numpy {np.__version__}, "
            f"scikit-image {skimage.__version__}, scikit-learn {sklearn.__version__}, "
            f"matplotlib {matplotlib.__version__}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    people.add_arguments(ap)
    args = ap.parse_args()
    try:
        chosen = people.choose(RAW, args.persons, args.prefix)
    except ValueError as e:
        ap.error(str(e))
    started = time.time()
    out_dir = RESULTS / f"vision_baseline_{datetime.now():%Y%m%d-%H%M%S}"
    print(f"Loading {RAW} ({', '.join(chosen)}) and computing HOG features...")
    corrections = load_corrections()
    clips, X = load_clips(corrections=corrections, persons=chosen)
    loaded_table = people.table([(c[0], c[1]) for c in clips], LABELS)
    print("Clips loaded, per person and label:\n" + "\n".join(loaded_table))
    persons = np.array([c[0] for c in clips])
    y = np.array([LABELS.index(c[1]) for c in clips])
    loaded = time.time()

    rng = np.random.default_rng(SEED)
    results = {}
    for window in WINDOWS:
        print(f"  window {window_name(window)}: {len(set(persons))} folds, plus {N_SHUFFLES} shuffled runs...")
        results[window] = (lopo(X, y, persons, window),
                           [lopo(X, y, persons, window, rng) for _ in range(N_SHUFFLES)])

    counts = ", ".join(f"{p} {np.sum(persons == p)}" for p in sorted(set(persons)))
    per_class = ", ".join(f"{name} {np.sum(y == i)}" for i, name in enumerate(LABELS))
    lines = ["=" * 78,
             "VISION BASELINE: HOG + logistic regression, leave one person out",
             f"Run {datetime.now():%Y-%m-%d %H:%M} with {python_line()}",
             f"Data: {len(clips)} clips ({counts}); {per_class}", *loaded_table,
             f"Label corrections ({CORRECTIONS.relative_to(REPO)}): "
             + (", ".join(f"{f} -> {new}" for f, new in corrections.items()) or "none"),
             f"Each clip: one frame every 20 ms from SHOOT {TIMES[0]:+.1f} s to {TIMES[-1]:+.1f} s; "
             f"HOG of 160x120, {X.shape[2]} numbers per frame",
             NOT_TUNED,
             "NOTE: " + DELAY_NOTE,
             "=" * 78]
    for window in WINDOWS:
        lines += [""] + report_window(window, *results[window], y, persons)
    lines += ["", f"Took {loaded - started:.0f} s to load, {time.time() - loaded:.0f} s to train "
                  f"and test."]

    out_dir.mkdir(parents=True)
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window", "person", "file", "label", "index"] + [f"p_{n}" for n in LABELS]
                   + ["answer_4class", "answer_3class"])
        for window in WINDOWS:
            p, answer4, answer3 = clip_answers(results[window][0], window)
            for (person, label, index, file), pc, a4, a3 in zip(clips, p, answer4, answer3):
                w.writerow([window_name(window), person, file, label, index]
                           + [f"{v:.4f}" for v in pc] + [LABELS[a4], LABELS[a3]])
    with open(out_dir / "accuracy_over_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window", "ms_after_shoot_cue", "test_person", "acc_4class", "n_clips",
                    "acc_3class", "n_throw_clips"])
        for window in WINDOWS:
            right4, right3 = over_time(results[window][0], y)
            for who in sorted(set(persons)) + ["all"]:
                sel = np.ones(len(y), bool) if who == "all" else persons == who
                sel3 = sel & (y < N_THROWS)
                for k, t in enumerate(TIMES):
                    w.writerow([window_name(window), round(t * 1000), who,
                                f"{right4[sel, k].mean():.3f}", sel.sum(),
                                f"{right3[sel3, k].mean():.3f}", sel3.sum()])
    plots = []
    for window in WINDOWS:
        path = out_dir / f"accuracy_over_time_{window[0]:.1f}-{window[1]:.1f}s.png"
        plot_over_time(window, results[window][0], y, persons, path)
        plots.append(path)
    lines += ["", f"Saved in {out_dir.relative_to(REPO)}:",
              "  summary.txt (this), predictions.csv, accuracy_over_time.csv"]
    lines += [f"  {p.name}" for p in plots]
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

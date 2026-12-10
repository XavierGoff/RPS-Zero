"""Vision v2: why does the HOG baseline (baseline_lopo.py) do so badly on people
it has never seen, and do simple changes to its features help? Laptop only. Run
from the repo root with the Anaconda Python (numpy, scikit-image, scikit-learn,
matplotlib):
    python training/vision_v2_lopo.py

Everything else is baseline_lopo.py's, imported from it, not copied: the same
clips and label corrections, the frames every 20 ms from SHOOT -0.5 s to +0.9 s,
the three training windows, leave one person out (LOPO), standardise + logistic
regression (C=1) with 4 classes, one answer per test clip averaged over the
window, and the shuffled-label leak check (the same shuffles for every variant,
so the baseline's leak check is reproduced exactly).

Everything below was fixed before any result was seen:
  1. Learning curve (the baseline's HOG): for each test person, train on 1, 2 and
     3 of the other three people, every combination (3 + 3 + 1 training sets),
     and score 3-class accuracy on the test person's throw clips. With all three
     it is the baseline itself.
  2. Feature variants, scored exactly like the baseline:
     baseline  HOG of the frame.
     a) norm   HOG of the frame after per-clip histogram equalisation: each pixel
               becomes the share of the clip's pixels before SHOOT (its frames from
               SHOOT -0.5 s to -0.02 s) that are no brighter than it. One mapping
               per clip, from frames the Pi would already have. A linear per-clip
               normalisation (scale and offset) would change nothing: HOG
               normalises each block, so it can't see a change of gain
               (test_vision_v2_lopo.py checks this).
     b) diff   HOG of (frame - the clip's frame at SHOOT -0.5 s), signed: only what
               has moved since then. The hand is mid-chant in that reference frame,
               so it leaves a ghost in every difference.
     c) stack  b at t - 80 ms, t - 40 ms and t, side by side: past frames only, as
               on the Pi. Needs frames back to SHOOT -0.58 s.
  3. For each variant and window: 3-class and 4-class accuracy with 95% Wilson
     CIs, the leak check, and the 3-class difference from the baseline with a
     paired bootstrap 95% CI (resampling throw clips, so it ignores that clips of
     one person are alike). Accuracy over time: at each 20 ms step, the share of
     throw clips whose frame there is classified right (3-class).
  4. Step 3, a small CNN, only if a variant's 3-class accuracy, averaged over the
     three windows, beats the baseline's by more than 10 points.

Output: printed, and saved in results/vision_v2_<date>/: summary.md (the numbers),
learning_curve.csv and .png, variants.csv (per window and test person),
predictions.csv (every clip's answer), accuracy_over_time.csv and .png.
"""

import csv
import itertools
import time
from datetime import datetime

import numpy as np

from baseline_lopo import (LABELS, N_SHUFFLES, N_THROWS, RAW, REPO, RESULTS, SEED, TIMES, WINDOWS,
                           clip_answers, fit_predict, hog_features, load_clips, lopo,
                           over_time, python_line, wilson, window_name)
import matplotlib.pyplot as plt  # after baseline_lopo, which sets the file-only backend
from label_corrections import load_corrections

STEP = 0.02                 # s between frame times
LAGS = (4, 2, 0)            # c) stack: the frames 80, 40 and 0 ms back, in 20 ms steps
EXT_TIMES = np.round(np.arange(TIMES[0] - LAGS[0] * STEP, TIMES[-1] + 1e-9, STEP), 2)
FIRST = LAGS[0]             # EXT_TIMES[FIRST:] are the baseline's TIMES
REF = FIRST                 # b) diff: the frame at SHOOT -0.5 s
BEFORE_SHOOT = (EXT_TIMES >= TIMES[0] - 1e-9) & (EXT_TIMES < -1e-9)  # a) norm: -0.5 to -0.02 s
assert np.array_equal(EXT_TIMES[FIRST:], TIMES)

VARIANTS = ("baseline", "norm", "diff", "stack")
NAMES = {"baseline": "baseline (HOG of the frame)",
         "norm": "a) per-clip histogram equalisation",
         "diff": "b) difference vs SHOOT -0.5 s",
         "stack": "c) b stacked at t-80, t-40, t ms"}
SHORT = {"baseline": "baseline", "norm": "a) equalised", "diff": "b) diff", "stack": "c) stacked diff"}
CNN_MARGIN = 0.10           # step 3 only if a variant beats the baseline by more than this
N_BOOT = 10_000             # paired bootstrap resamples

INK, MUTED, GRID, SURFACE = "#222222", "#555555", "#888888", "#fcfcfb"
VARIANT_COLOURS = {"baseline": INK, "norm": "#2a78d6", "diff": "#eb6834", "stack": "#1baf7a"}
PERSON_STYLE = (("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#eda100", "D"))


# --- Features ---------------------------------------------------------------------------

def equalise(frames, reference):
    """Each pixel of `frames` -> the share of `reference`'s pixels no brighter (0-1)."""
    ref = np.sort(reference, axis=None)
    return np.searchsorted(ref, frames, side="right") / ref.size


def hog_all(images):
    return np.stack([hog_features(image) for image in images]).astype(np.float32)


def variant_features(frames):
    """One clip's 120x160 frames at EXT_TIMES -> {variant: X[time]} at TIMES."""
    frames = frames.astype(np.float64)
    diff = hog_all(frames - frames[REF])
    return {"baseline": hog_all(frames[FIRST:]),
            "norm": hog_all(equalise(frames[FIRST:], frames[BEFORE_SHOOT])),
            "diff": diff[FIRST:],
            "stack": np.concatenate([diff[FIRST - lag:len(diff) - lag] for lag in LAGS], axis=1)}


def build_features(frames):
    """frames[clip, ext time] -> {variant: X[clip, time, feature]}."""
    X = None
    for i, clip in enumerate(frames):
        features = variant_features(clip)
        if X is None:
            X = {v: np.empty((len(frames),) + a.shape, np.float32) for v, a in features.items()}
        for v, a in features.items():
            X[v][i] = a
    return X


# --- 1. Learning curve ------------------------------------------------------------------

def training_sets(people, test_person):
    """Every set of 1, 2, ... of the other people: [(how many, (person, ...)), ...]."""
    others = [p for p in people if p != test_person]
    return [(k, s) for k in range(1, len(others) + 1) for s in itertools.combinations(others, k)]


def learning_curve(X, y, persons, windows=WINDOWS):
    """One row per window, test person and training set: 3-class right / throw clips."""
    people = sorted(set(persons))
    rows = []
    for window in windows:
        for test_person in people:
            test = persons == test_person
            throw = y[test] < N_THROWS
            for k, subset in training_sets(people, test_person):
                probs = fit_predict(X, y, np.isin(persons, subset), test, window)
                answer3 = clip_answers(probs, window)[2]
                rows.append({"window": window, "test_person": test_person,
                             "train_people": subset, "k": k,
                             "right": int(np.sum(answer3[throw] == y[test][throw])),
                             "n": int(throw.sum())})
    return rows


def curve_points(rows, window, k):
    """All test clips over every run with k training people: (pooled accuracy, runs)."""
    runs = [r for r in rows if r["window"] == window and r["k"] == k]
    return sum(r["right"] for r in runs) / sum(r["n"] for r in runs), runs


# --- 2. Variants --------------------------------------------------------------------------

def evaluate(X, y, persons):
    """{(variant, window): (probs, [probs with shuffled training labels, ...])}."""
    results = {}
    for variant in VARIANTS:
        rng = np.random.default_rng(SEED)  # the baseline's shuffles, for every variant
        for window in WINDOWS:
            print(f"  {SHORT[variant]:<16} {window_name(window)}: 4 folds + {N_SHUFFLES} shuffled")
            results[variant, window] = (lopo(X[variant], y, persons, window),
                                        [lopo(X[variant], y, persons, window, rng)
                                         for _ in range(N_SHUFFLES)])
    return results


def paired_bootstrap(right, right_base, seed=SEED, n_boot=N_BOOT):
    """95% CI of mean(right) - mean(right_base), resampling the same clips for both."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(right), size=(n_boot, len(right)))
    diffs = right[idx].mean(axis=1) - right_base[idx].mean(axis=1)
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def variant_rows(results, y, persons):
    """One row per variant, window and test person (and "all")."""
    throw = y < N_THROWS
    rows = []
    for variant in VARIANTS:
        for window in WINDOWS:
            probs, shuffled = results[variant, window]
            _, answer4, answer3 = clip_answers(probs, window)
            base3 = clip_answers(results["baseline", window][0], window)[2]
            for who in ["all"] + sorted(set(persons)):
                sel = np.ones(len(y), bool) if who == "all" else persons == who
                sel3 = sel & throw
                right3, base_right3 = answer3[sel3] == y[sel3], base3[sel3] == y[sel3]
                row = {"variant": variant, "window": window, "test_person": who,
                       "right3": int(right3.sum()), "n3": int(sel3.sum()),
                       "right4": int(np.sum(answer4[sel] == y[sel])), "n4": int(sel.sum()),
                       "called_idle": int(np.sum(answer4[sel3] == N_THROWS)),
                       "diff3": right3.mean() - base_right3.mean()}
                if who == "all":
                    row["leak4"] = np.mean([np.mean(clip_answers(p, window)[1] == y)
                                            for p in shuffled])
                    row["leak3"] = np.mean([np.mean(clip_answers(p, window)[2][throw] == y[throw])
                                            for p in shuffled])
                    row["diff3_ci"] = (paired_bootstrap(right3.astype(float),
                                                        base_right3.astype(float))
                                       if variant != "baseline" else (0.0, 0.0))
                rows.append(row)
    return rows


def mean_gains(vrows):
    """Each variant's 3-class gain over the baseline, averaged over the windows."""
    return {v: np.mean([r["diff3"] for r in vrows if r["variant"] == v and r["test_person"] == "all"])
            for v in VARIANTS[1:]}


# --- Output: tables ---------------------------------------------------------------------

def acc_ci(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} ({lo:.0%}-{hi:.0%})"


def points(d):
    return f"{d * 100:+.1f}"


def window_label(window):
    return f"+{window[0]:.1f}-{window[1]:.1f} s"


def summary_lines(clips, X, y, persons, lrows, vrows, gains, took):
    counts = ", ".join(f"{p} {np.sum(persons == p)}" for p in sorted(set(persons)))
    per_class = ", ".join(f"{name} {np.sum(y == i)}" for i, name in enumerate(LABELS))
    n_throw = int(np.sum(y < N_THROWS))
    lines = ["# Vision v2 results", "",
             f"- Run: {datetime.now():%Y-%m-%d %H:%M}, {python_line()}",
             f"- Data: {len(clips)} clips ({counts}); {per_class}; {n_throw} throw clips",
             f"- Frames: every 20 ms, SHOOT {TIMES[0]:+.1f} to {TIMES[-1]:+.1f} s; features per "
             f"frame: " + ", ".join(f"{SHORT[v]} {X[v].shape[2]}" for v in VARIANTS),
             "- Leave one person out; 3-class = throw clips, idle ignored (chance 33%); "
             "4-class = all clips (chance 25%)",
             f"- Took {took:.0f} s", "",
             "## 1. Learning curve: baseline HOG + LR, 3-class accuracy", "",
             "All test clips pooled over every (test person, training set) run; "
             "range over runs in brackets.", ""]
    ks = sorted({r["k"] for r in lrows})
    header = ["Training window"]
    for k in ks:
        n_runs = len(curve_points(lrows, WINDOWS[0], k)[1])
        header.append(f"{k} {'person' if k == 1 else 'people'} ({n_runs} runs)")
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for window in WINDOWS:
        cells = [window_label(window)]
        for k in ks:
            acc, runs = curve_points(lrows, window, k)
            accs = [r["right"] / r["n"] for r in runs]
            cells.append(f"{acc:.0%} ({min(accs):.0%}-{max(accs):.0%})")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 2. Feature variants: accuracy per training window (95% CI)", "",
              f"| Variant | Window | 3-class ({n_throw} throw clips) | vs baseline, points "
              f"(95% CI) | 4-class ({len(y)} clips) | Leak check 3-class / 4-class |",
              "|---|---|---|---|---|---|"]
    for r in (r for r in vrows if r["test_person"] == "all"):
        lo, hi = r["diff3_ci"]
        diff = "-" if r["variant"] == "baseline" else f"{points(r['diff3'])} ({points(lo)} to {points(hi)})"
        lines.append(f"| {SHORT[r['variant']]} | {window_label(r['window'])} | "
                     f"{acc_ci(r['right3'], r['n3'])} | {diff} | {acc_ci(r['right4'], r['n4'])} | "
                     f"{r['leak3']:.0%} / {r['leak4']:.0%} |")
    lines += ["", "3-class gain over the baseline, mean of the 3 windows (points): "
              + ", ".join(f"{SHORT[v]} {points(g)}" for v, g in gains.items()), "",
              "Accuracy over time: accuracy_over_time.png, accuracy_over_time.csv", "",
              "## 3. Small CNN", ""]
    best = max(gains, key=gains.get)
    lines.append(f"Rule: only if a variant's mean 3-class gain > {points(CNN_MARGIN)} points. "
                 f"Best: {SHORT[best]} {points(gains[best])} points -> "
                 + ("run." if gains[best] > CNN_MARGIN else "skipped."))
    return lines


def write_csvs(out_dir, clips, y, persons, lrows, vrows, results):
    with open(out_dir / "learning_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window", "test_person", "train_people", "n_train_people", "right_3class",
                    "n_throw_clips", "acc_3class"])
        for r in lrows:
            w.writerow([window_name(r["window"]), r["test_person"], "+".join(r["train_people"]),
                        r["k"], r["right"], r["n"], f"{r['right'] / r['n']:.3f}"])
    with open(out_dir / "variants.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "window", "test_person", "right_3class", "n_throw_clips",
                    "acc_3class", "ci_lo_3class", "ci_hi_3class", "right_4class", "n_clips",
                    "acc_4class", "ci_lo_4class", "ci_hi_4class", "throw_clips_called_idle",
                    "diff_3class_vs_baseline", "diff_ci_lo", "diff_ci_hi",
                    "leak_acc_3class", "leak_acc_4class"])
        for r in vrows:
            lo3, hi3 = wilson(r["right3"], r["n3"])
            lo4, hi4 = wilson(r["right4"], r["n4"])
            ci = r.get("diff3_ci")
            w.writerow([r["variant"], window_name(r["window"]), r["test_person"],
                        r["right3"], r["n3"], f"{r['right3'] / r['n3']:.3f}", f"{lo3:.3f}",
                        f"{hi3:.3f}", r["right4"], r["n4"], f"{r['right4'] / r['n4']:.3f}",
                        f"{lo4:.3f}", f"{hi4:.3f}", r["called_idle"], f"{r['diff3']:.3f}",
                        f"{ci[0]:.3f}" if ci else "", f"{ci[1]:.3f}" if ci else "",
                        f"{r['leak3']:.3f}" if "leak3" in r else "",
                        f"{r['leak4']:.3f}" if "leak4" in r else ""])
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "window", "person", "file", "label", "index"]
                   + [f"p_{n}" for n in LABELS] + ["answer_4class", "answer_3class"])
        for (variant, window), (probs, _) in results.items():
            p, answer4, answer3 = clip_answers(probs, window)
            for (person, label, index, file), pc, a4, a3 in zip(clips, p, answer4, answer3):
                w.writerow([variant, window_name(window), person, file, label, index]
                           + [f"{v:.4f}" for v in pc] + [LABELS[a4], LABELS[a3]])
    with open(out_dir / "accuracy_over_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "window", "ms_after_shoot_cue", "test_person", "acc_3class",
                    "ci_lo_3class", "ci_hi_3class", "n_throw_clips", "acc_4class", "n_clips"])
        for (variant, window), (probs, _) in results.items():
            right4, right3 = over_time(probs, y)
            for who in ["all"] + sorted(set(persons)):
                sel = np.ones(len(y), bool) if who == "all" else persons == who
                sel3 = sel & (y < N_THROWS)
                for t, k3, k4 in zip(TIMES, right3[sel3].sum(axis=0), right4[sel].sum(axis=0)):
                    lo, hi = wilson(int(k3), int(sel3.sum()))
                    w.writerow([variant, window_name(window), round(t * 1000), who,
                                f"{k3 / sel3.sum():.3f}", f"{lo:.3f}", f"{hi:.3f}", sel3.sum(),
                                f"{k4 / sel.sum():.3f}", sel.sum()])


# --- Output: plots ----------------------------------------------------------------------

def tidy(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def spread(values, gap):
    """Label heights for `values`, pushed apart to at least `gap`, order kept."""
    out = np.array(values, float)
    order = np.argsort(out)
    for prev, cur in zip(order, order[1:]):
        out[cur] = max(out[cur], out[prev] + gap)
    return out


def plot_learning_curve(lrows, path):
    people = sorted({r["test_person"] for r in lrows})
    ks = sorted({r["k"] for r in lrows})
    offsets = np.linspace(-0.12, 0.12, len(people))
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(13, 4.6), sharey=True, facecolor=SURFACE)
    for ax, window in zip(axes, WINDOWS):
        ax.axhline(100 / 3, color=GRID, ls=":", lw=1)
        ax.text(ks[-1] + 0.3, 100 / 3 + 1.5, "chance 33%", fontsize=8, color=MUTED, ha="right")
        for person, offset, (colour, marker) in zip(people, offsets, PERSON_STYLE):
            runs = [r for r in lrows if r["window"] == window and r["test_person"] == person]
            ax.scatter([r["k"] + offset for r in runs], [100 * r["right"] / r["n"] for r in runs],
                       s=36, color=colour, marker=marker, edgecolor=SURFACE, linewidth=1, zorder=3,
                       label=f"test person {person}")
        means = [100 * curve_points(lrows, window, k)[0] for k in ks]
        ax.plot(ks, means, color=INK, lw=2, marker="o", ms=7, zorder=4,
                label="all test clips pooled")
        for k, m in zip(ks, means):  # right of the dodged marks, on a surface patch
            ax.annotate(f"{m:.0f}%", (k, m), xytext=(26, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK, fontweight="bold", zorder=5,
                        bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none"})
        ax.set_xticks(ks)
        ax.set_xlim(ks[0] - 0.4, ks[-1] + 0.6)
        ax.set_ylim(0, 100)
        ax.set_xlabel("people in the training set")
        ax.set_title(f"trained on {window_name(window)} after SHOOT", fontsize=10)
        tidy(ax)
    axes[0].set_ylabel("3-class accuracy on the test person's throw clips (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle("Learning curve, leave one person out: HOG + logistic regression trained on "
                 "1, 2 or 3 of the other people (one mark per training set)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def plot_over_time(results, y, path):
    throw = y < N_THROWS
    n = int(throw.sum())
    lo, hi = wilson(n // 2, n)
    t_ms = TIMES * 1000
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(15, 4.8), sharey=True, facecolor=SURFACE)
    for ax, window in zip(axes, WINDOWS):
        ax.axvspan(window[0] * 1000, window[1] * 1000, color=GRID, alpha=0.12,
                   label="training window")
        ax.axhline(100 / 3, color=GRID, ls=":", lw=1, label="chance 33%")
        ax.axvline(0, color="#c0392b", ls="--", lw=1.2, label="SHOOT cue (sent to screen)")
        ends = []
        for variant in VARIANTS:
            right3 = over_time(results[variant, window][0], y)[1][throw]
            acc = 100 * right3.mean(axis=0)
            ax.plot(t_ms, acc, color=VARIANT_COLOURS[variant], lw=2.2 if variant == "baseline" else 1.5,
                    label=NAMES[variant], zorder=4 if variant == "baseline" else 3)
            ends.append(acc[-1])
        if ax is axes[-1]:
            for variant, height in zip(VARIANTS, spread(ends, 6)):
                ax.annotate(SHORT[variant], (t_ms[-1], height), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK,
                            annotation_clip=False)
        ax.set_ylim(0, 100)
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_xlabel("ms after the SHOOT cue (display delay unmeasured)")
        ax.set_title(f"trained on {window_name(window)} after SHOOT", fontsize=10)
        tidy(ax)
    axes[0].set_ylabel(f"% of the {n} throw clips right at that frame (3-class)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("Accuracy over time per feature variant, leave one person out "
                 f"(each point: {n} clips, 95% CI about ±{50 * (hi - lo):.0f} points)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


# --- Main -------------------------------------------------------------------------------

def main():
    started = time.time()
    out_dir = RESULTS / f"vision_v2_{datetime.now():%Y%m%d-%H%M%S}"
    print(f"Loading {RAW} (frames SHOOT {EXT_TIMES[0]:+.2f} to {EXT_TIMES[-1]:+.2f} s)...")
    clips, frames = load_clips(corrections=load_corrections(), times=EXT_TIMES,
                               features=lambda small: small.astype(np.float32))
    persons = np.array([c[0] for c in clips])
    y = np.array([LABELS.index(c[1]) for c in clips])
    print(f"  {len(clips)} clips. Computing the HOG features of every variant...")
    X = build_features(frames)
    del frames

    print("1. Learning curve (baseline HOG):")
    lrows = learning_curve(X["baseline"], y, persons)
    print("2. Feature variants:")
    results = evaluate(X, y, persons)
    vrows = variant_rows(results, y, persons)
    gains = mean_gains(vrows)

    out_dir.mkdir(parents=True)
    write_csvs(out_dir, clips, y, persons, lrows, vrows, results)
    plot_learning_curve(lrows, out_dir / "learning_curve.png")
    plot_over_time(results, y, out_dir / "accuracy_over_time.png")
    lines = summary_lines(clips, X, y, persons, lrows, vrows, gains, time.time() - started)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved in {out_dir.relative_to(REPO)}")


if __name__ == "__main__":
    main()

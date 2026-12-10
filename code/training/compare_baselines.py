"""Two vision baseline runs side by side, e.g. before and after a label correction.

Laptop only, standard library. Run from the repo root:
    python training/compare_baselines.py results/vision_baseline_<old> results/vision_baseline_<new>

Reads each run's predictions.csv (and its leak check from summary.txt) and prints, per
window: 4-class and 3-class accuracy, throw clips called idle, the leak check, and the
same per test person; then every clip whose label or scored answer changed.
"""

import argparse
import csv
import re
from pathlib import Path


def load(folder):
    """{(window, person, file): row}. Runs before 2026-11-19 have no file column."""
    rows = {}
    with open(Path(folder) / "predictions.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            file = r.get("file") or f"{r['label']}_{int(r['index']):03d}.npz"
            rows[(r["window"], r["person"], file)] = r
    return rows


def leak_checks(folder):
    """{"+0.2-0.7 s": "25% / 30%"}: 4-class / 3-class accuracy with shuffled training labels."""
    text = (Path(folder) / "summary.txt").read_text(encoding="utf-8")
    return {f"{w} s": f"{a}% / {b}%" for w, (a, b) in zip(
        re.findall(r"WINDOW (\S+) s after", text),
        re.findall(r"leak check.*?4-class (\d+)%, 3-class (\d+)%", text))}


def score(rows, window, person=None):
    """(4-class right, clips, 3-class right, throw clips, throw clips called idle)."""
    sel = [r for (w, p, _), r in rows.items() if w == window and person in (None, p)]
    throws = [r for r in sel if r["label"] != "idle"]
    return (sum(r["answer_4class"] == r["label"] for r in sel), len(sel),
            sum(r["answer_3class"] == r["label"] for r in throws), len(throws),
            sum(r["answer_4class"] == "idle" for r in throws))


def scored(r):
    """What counts for a clip: its label, 4-class answer and (throw clips only) 3-class answer."""
    return r["label"], r["answer_4class"], None if r["label"] == "idle" else r["answer_3class"]


def main(old_dir, new_dir):
    old, new = load(old_dir), load(new_dir)
    if old.keys() != new.keys():
        raise SystemExit("The two runs don't have the same windows and clips")
    old_leak, new_leak = leak_checks(old_dir), leak_checks(new_dir)
    windows = sorted({w for w, _, _ in old}, key=lambda w: float(w.split("-")[0]))
    persons = sorted({p for _, p, _ in old})
    pct = lambda right, n: f"{right}/{n} = {100 * right / n:.0f}%"

    print(f"old: {Path(old_dir).name}\nnew: {Path(new_dir).name}")
    for w in windows:
        o, n = score(old, w), score(new, w)
        print(f"\nWINDOW {w} after SHOOT{'':12}{'old':>14}{'new':>16}   change")
        print(f"  4-class, all clips (chance 25%) {pct(*o[:2]):>14}{pct(*n[:2]):>16}   {n[0] - o[0]:+d}")
        print(f"  3-class, throw clips (33%)      {pct(*o[2:4]):>14}{pct(*n[2:4]):>16}   {n[2] - o[2]:+d}")
        print(f"  throw clips called idle         {o[4]:>14}{n[4]:>16}   {n[4] - o[4]:+d}")
        print(f"  leak check, 4-class / 3-class   {old_leak.get(w, '?'):>14}{new_leak.get(w, '?'):>16}")
        for p in persons:
            o, n = score(old, w, p), score(new, w, p)
            print(f"    {p}  4-class {pct(*o[:2]):>13} -> {pct(*n[:2]):<13}"
                  f"  3-class {pct(*o[2:4]):>12} -> {pct(*n[2:4])}")

    changed = sorted((k for k in old if scored(old[k]) != scored(new[k])),
                     key=lambda k: (windows.index(k[0]), k[1], k[2]))
    print(f"\nClips whose label or scored answer changed ({len(changed)} of {len(old)} "
          f"clip-window answers), old -> new:")
    for k in changed:
        (label0, a0, b0), (label1, a1, b1) = scored(old[k]), scored(new[k])
        mark = lambda answer, label: "right" if answer == label else "wrong"
        line = (f"  {k[0]:<11} {k[1]}/{k[2]:<17} label {label0}->{label1:<9} "
                f"4-class {a0}->{a1} ({mark(a0, label0)}->{mark(a1, label1)})")
        if b1 is not None:
            line += f"   3-class {b0}->{b1} ({mark(b0, label0)}->{mark(b1, label1)})"
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two vision baseline runs side by side.")
    parser.add_argument("old", help="a results/vision_baseline_<date> folder")
    parser.add_argument("new", help="another one, e.g. after a label correction")
    args = parser.parse_args()
    main(args.old, args.new)

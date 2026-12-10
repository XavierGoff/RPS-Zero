"""Label audit: one contact sheet per label, to spot mislabelled clips at a glance.

Laptop only: numpy and matplotlib. Run from the repo root with the Anaconda Python:
    python training/label_sheet.py

Saves results/label_sheets/<label>.png for rock, paper and scissors: one tile per
clip, titled person/file, showing the frame at its landing (mark_landing.py) or at
SHOOT +300 ms if it has none. Labels have data/label_corrections.csv applied, and a
corrected clip's tile says what its file name says. The raw clips are only read.
"""

import matplotlib
matplotlib.use("Agg")  # straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from label_corrections import clip_label, load_corrections, name_label
from mark_landing import RAW, REPO, THROWS, find_landing, load, motion

OUT_DIR = REPO / "results" / "label_sheets"
FALLBACK_S = 0.300  # no landing: show SHOOT +300 ms
COLUMNS = 5


def main():
    corrections = load_corrections()
    tiles = {label: [] for label in THROWS}
    for path in sorted(RAW.glob("*/*.npz")):
        label = clip_label(path, corrections)
        if label not in THROWS:
            continue
        frames, stamps, shoot = load(path)
        if shoot is None:
            print(f"  skipped {path.parent.name}/{path.name}: the SHOOT cue was never shown")
            continue
        t, _, s = motion(frames, stamps)
        land, _, _ = find_landing(t, s, shoot)
        when = shoot + FALLBACK_S if land is None else land
        note = (f"no landing: SHOOT +{FALLBACK_S * 1e3:.0f} ms" if land is None
                else f"landing {(land - shoot) * 1e3:+.0f} ms")
        if name_label(path) != label:
            note += f"; corrected from {name_label(path)}"
        tiles[label].append((f"{path.parent.name}/{path.name}", note,
                             frames[np.abs(stamps - when).argmin()]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, items in tiles.items():
        rows = -(-len(items) // COLUMNS)
        fig, axes = plt.subplots(rows, COLUMNS, figsize=(3.2 * COLUMNS, 2.8 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (name, note, frame) in zip(axes.flat, items):
            ax.imshow(frame, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{name}\n{note}", fontsize=9)
        fig.suptitle(f"{label}: {len(items)} clips, the frame at landing "
                     f"(or SHOOT +{FALLBACK_S * 1e3:.0f} ms if none)", fontsize=13)
        fig.tight_layout()
        out = OUT_DIR / f"{label}.png"
        out.unlink(missing_ok=True)  # overwriting an older PNG in this OneDrive folder failed
        fig.savefig(out, dpi=100)
        plt.close(fig)
        print(f"Saved {out.relative_to(REPO)} ({len(items)} clips)")


if __name__ == "__main__":
    main()

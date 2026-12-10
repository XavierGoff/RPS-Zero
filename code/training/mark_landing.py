"""Mark when each throw lands: the moment the hand stops moving and holds its shape.

Laptop only: numpy, plus matplotlib for --check and --mark. Run from the repo root
with the Anaconda Python:
    python training/mark_landing.py                                     # -> data/landing.csv
    python training/mark_landing.py --check data/raw/p01/rock_000.npz   # PNG to check by eye
    python training/mark_landing.py --mark data/raw/p01/rock_000.npz    # mark it by hand
    python training/mark_landing.py --compare                           # detector vs hand marks

--mark opens the clip at SHOOT -700 ms. Left/right step one frame (~7 ms),
shift+left/right ten; R marks "shape readable", C "shape complete", Q quits. Each
press appends a row to data/hand_marks.csv straight away; per clip, the latest
mark of each kind counts. The detector's landing isn't shown, so it can't steer
the marks. --compare prints detector landing minus the "complete" mark.

Labels are the file names' with data/label_corrections.csv applied.
For each rock/paper/scissors clip in data/raw/<person>/*.npz:
  1. Motion = mean absolute difference between consecutive frames (grey levels),
     timed halfway between the two frames, smoothed over 5 frames.
  2. Noise floor = the 10th percentile of the smoothed motion. Sensor noise alone
     gives a still scene 3-13 grey levels of "motion" (most for p03), so every
     level below is measured above this floor.
  3. Scale = the biggest motion before SHOOT (the chant pumps, or an early throw).
     Still = below floor + 20% of the scale for 100 ms. A big peak = the highest
     point within +-50 ms that rises >= 1/3 of the scale above the floor; smaller
     bumps (finger adjustments, drift after landing) break a still stretch but
     are not movements of their own. The scale isn't the post-SHOOT peak: when the
     hand lands before SHOOT, that peak is noise or the hand moving away.
  4. The throw = the last big peak before the hand holds still, searched from
     SHOOT -600 ms to +900 ms. Going through the big peaks in order, a peak counts
     when motion goes still (100 ms) before the next big peak, and that still
     stretch is the hold when:
       - no big peak follows for 400 ms (or none before the clip ends). Shorter
         pauses belong to the chant: p02 often pauses 190-320 ms between the pump
         on SHOOT and the throw, and real holds last >=456 ms in these clips, so
         400 ms sits in the gap; and
       - the next big peak comes after SHOOT. p02 sometimes waits still ~500 ms
         before SHOOT and then throws (p02/paper_000), but a hand that is still
         through SHOOT has landed.
     Big peaks after the hold are the hand moving away and are ignored: taking
     the last peak alone would pick them in 3 p05 clips. The search starts at the
     last big peak before -600 ms, since the hand may already be still by then
     (p05/paper_002's throw peaks at -644 ms).
  5. Landing = the start of the hold's still stretch, before or after SHOOT (note
     column). It is left blank only if the hand never holds ("not settled").
The SHOOT cue time is when it was sent to the screen; the display delay was never
measured, so the player saw it somewhat later.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from label_corrections import clip_label, load_corrections

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
OUT_CSV = REPO / "data" / "landing.csv"
CHECK_DIR = REPO / "results" / "landing_check"
MARKS_CSV = REPO / "data" / "hand_marks.csv"
THROWS = ("rock", "paper", "scissors")
MARK_FIELDS = ("person", "file", "label", "mark", "frame", "t", "ms_after_shoot", "marked_at")
MARK_START_S = -0.700   # --mark opens on the frame nearest SHOOT -700 ms
MARK_KEYS = {"r": "readable", "R": "readable", "c": "complete", "C": "complete"}
STEPS = {"left": -1, "right": 1, "shift+left": -10, "shift+right": 10}

SMOOTH_FRAMES = 5       # ~34 ms at 147 fps; centred, so it doesn't shift the landing time
FLOOR_PERCENTILE = 10   # every clip has still stretches (before the chant, the hold); unlike
                        # the minimum, the 10th percentile ignores one-frame dips
QUIET = 0.20            # still = below floor + 20% of the scale...
HOLD_S = 0.100          # ...for 100 ms (~15 frames): a stop, not a turn-around mid-movement
BIG = 1 / 3             # a big peak rises >= 1/3 of the scale above the floor
PEAK_HALF_S = 0.050     # one peak per movement: the highest point within +-50 ms
WINDOW_S = (-0.600, 0.900)  # where the throw's peak is searched, s after SHOOT
SHOW_S = 0.400          # the hold: no big peak for 400 ms after the hand goes still
STRIP_STEP_S = 0.050    # --check: 8 frames 50 ms apart (frames 7 ms apart look identical)


def motion(frames, stamps):
    """Times (midway between frames), per-frame motion and smoothed motion."""
    diff = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))
    padded = np.pad(diff, SMOOTH_FRAMES // 2, mode="edge")  # no false dip at the clip ends
    smooth = np.convolve(padded, np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES, mode="valid")
    return (stamps[1:] + stamps[:-1]) / 2, diff, smooth


def stays_below(t, s, thr, i):
    """Motion stays below thr from t[i] to t[i] + HOLD_S (False if the clip ends first)."""
    if t[-1] < t[i] + HOLD_S:
        return False
    return bool((s[i:np.searchsorted(t, t[i] + HOLD_S, side="right")] < thr).all())


def find_landing(t, s, shoot):
    """(landing time or None, note, dict of levels and peaks for the plot)."""
    floor = np.percentile(s, FLOOR_PERCENTILE)
    scale = s[t < shoot].max() - floor
    thr, big = floor + QUIET * scale, floor + BIG * scale
    peaks = [i for i in range(1, len(s) - 1)
             if s[i] >= big and s[i] == s[np.abs(t - t[i]) <= PEAK_HALF_S].max()]
    info = {"floor": floor, "thr": thr, "big": big, "peaks": peaks, "throw": None}
    first = max([n for n, i in enumerate(peaks) if t[i] < shoot + WINDOW_S[0]], default=0)
    for n in range(first, len(peaks)):
        i = peaks[n]
        if t[i] > shoot + WINDOW_S[1]:
            break
        nxt = peaks[n + 1] if n + 1 < len(peaks) else None
        still = next((j for j in range(i, len(s) if nxt is None else nxt)
                      if stays_below(t, s, thr, j)), None)
        if still is None:
            continue  # the next movement starts before the hand stops
        if nxt is None or (t[nxt] - t[still] >= SHOW_S and t[nxt] > shoot):
            info["throw"] = i
            return t[still], "before SHOOT" if t[still] < shoot else "after SHOOT", info
    return None, "not settled", info


def load(path):
    """frames, timestamps, SHOOT cue time (None if the cue was never shown)."""
    z = np.load(path, allow_pickle=False)
    cues = z["cue_times"]
    return z["frames"], z["timestamps"], (cues[3] if len(cues) >= 4 else None)


def mark_all():
    rows, corrections = [], load_corrections()
    for path in sorted(RAW.glob("*/*.npz")):
        label = clip_label(path, corrections)
        if label not in THROWS:
            continue
        frames, stamps, shoot = load(path)
        if shoot is None:
            print(f"  skipped {path.parent.name}/{path.name}: the SHOOT cue was never shown")
            continue
        t, _, s = motion(frames, stamps)
        land, note, _ = find_landing(t, s, shoot)
        rows.append({"person": path.parent.name, "file": path.name, "label": label,
                     "shoot_cue_t": f"{shoot:.4f}",
                     "landing_t": "" if land is None else f"{land:.4f}",
                     "landing_minus_shoot_ms": "" if land is None else f"{(land - shoot) * 1e3:.0f}",
                     "note": note})
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"Saved {len(rows)} clips to {OUT_CSV.relative_to(REPO)}\n")
    print("landing - SHOOT (ms); negative = landed before the SHOOT cue was sent")
    for person in sorted({r["person"] for r in rows}) + ["all"]:
        mine = [r for r in rows if person in ("all", r["person"])]
        ms = np.array([float(r["landing_minus_shoot_ms"]) for r in mine if r["landing_t"]])
        notes = [r["note"] for r in mine]
        stats = (f"median {np.median(ms):+5.0f}  IQR {np.percentile(ms, 25):+5.0f} to "
                 f"{np.percentile(ms, 75):+5.0f}  range {ms.min():+5.0f} to {ms.max():+5.0f}"
                 if len(ms) else "no landings")
        print(f"  {person:<4} {len(ms):>2}/{len(mine):<2} {stats}   before SHOOT "
              f"{notes.count('before SHOOT'):>2}, after {notes.count('after SHOOT'):>2}, "
              f"not settled {notes.count('not settled')}")


def check(path):
    import matplotlib
    matplotlib.use("Agg")  # straight to a file, no window
    import matplotlib.pyplot as plt

    path = Path(path)
    frames, stamps, shoot = load(path)
    if shoot is None:
        raise SystemExit(f"{path}: the SHOOT cue was never shown")
    t, raw, s = motion(frames, stamps)
    land, note, info = find_landing(t, s, shoot)
    centre = shoot if land is None else land
    picks = np.abs(stamps[:, None] - (centre + STRIP_STEP_S * np.arange(-4, 4))).argmin(axis=0)

    fig = plt.figure(figsize=(16, 6.4))
    grid = fig.add_gridspec(2, 8, height_ratios=(1, 1.3))
    for k, i in enumerate(picks):
        ax = fig.add_subplot(grid[0, k])
        ax.imshow(frames[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{(stamps[i] - centre) * 1e3:+.0f} ms\n(SHOOT {(stamps[i] - shoot) * 1e3:+.0f})",
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set(color="#222222" if k == 4 else "#bbbbbb", linewidth=3 if k == 4 else 0.5)

    ax = fig.add_subplot(grid[1, :])
    ms = (t - shoot) * 1e3
    ax.axvspan(WINDOW_S[0] * 1e3, WINDOW_S[1] * 1e3, color="#888888", alpha=0.07,
               label="throw search window")
    ax.plot(ms, raw, color="#bbbbbb", lw=1, label="per frame")
    ax.plot(ms, s, color="#2a78d6", lw=2, label=f"smoothed ({SMOOTH_FRAMES} frames)")
    ax.axhline(info["floor"], color="#888888", ls="--", lw=1,
               label=f"noise floor ({FLOOR_PERCENTILE}th percentile)")
    ax.axhline(info["thr"], color="#eb6834", ls=":", lw=1.5,
               label=f"still: floor + {QUIET:.0%} of pre-SHOOT max")
    ax.axhline(info["big"], color="#888888", ls=":", lw=1, label="big peak: floor + 1/3")
    ax.plot(ms[info["peaks"]], s[info["peaks"]], "o", color="#2a78d6", ms=5, label="big peaks")
    if info["throw"] is not None:
        ax.plot(ms[info["throw"]], s[info["throw"]], "o", color="#222222", ms=9, label="the throw")
    ax.axvline(0, color="#c0392b", ls="--", lw=1.5, label="SHOOT cue (sent to screen)")
    if land is not None:
        lm = (land - shoot) * 1e3
        ax.axvline(lm, color="#222222", lw=1.5, label=f"landing {lm:+.0f} ms")
        ax.axvspan(lm, lm + HOLD_S * 1e3, color="#222222", alpha=0.12,
                   label=f"{HOLD_S * 1e3:.0f} ms still")
    frame_ms = (stamps[picks] - shoot) * 1e3
    ax.plot(frame_ms, np.interp(frame_ms, ms, s), "|", color="#222222", ms=14, mew=2,
            label="the 8 frames above")
    ax.set_xlabel("ms after the SHOOT cue")
    ax.set_ylabel("mean |frame difference| (grey levels)")
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, loc="upper left", frameon=False, ncol=3)
    result = (f"landing {(land - shoot) * 1e3:+.0f} ms ({note})" if land is not None
              else f"no landing ({note}); frames centred on SHOOT")
    fig.suptitle(f"{path.parent.name}/{path.name} ({clip_label(path, load_corrections())}): "
                 f"{result}", fontsize=12)
    fig.tight_layout()

    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    out = CHECK_DIR / f"{path.parent.name}_{path.stem}.png"
    out.unlink(missing_ok=True)  # overwriting an older PNG in this OneDrive folder failed (Errno 22)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"{path.parent.name}/{path.name}: {result}\nSaved {out.relative_to(REPO)}")


def latest_marks():
    """{(person, file): {"readable": row, "complete": row}}: the last mark of each kind wins."""
    marks = {}
    if MARKS_CSV.exists():
        with open(MARKS_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                marks.setdefault((row["person"], row["file"]), {})[row["mark"]] = row
    return marks


def append_mark(row):
    new = not MARKS_CSV.exists()
    with open(MARKS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MARK_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def mark(path):
    import matplotlib.pyplot as plt

    path = Path(path)
    frames, stamps, shoot = load(path)
    if shoot is None:
        raise SystemExit(f"{path}: the SHOOT cue was never shown")
    person, label = path.parent.name, clip_label(path, load_corrections())
    done = {kind: float(row["ms_after_shoot"])
            for kind, row in latest_marks().get((person, path.name), {}).items()}
    state = {"i": int(np.abs(stamps - (shoot + MARK_START_S)).argmin())}

    fig, ax = plt.subplots(figsize=(8, 6.8))
    handler = getattr(fig.canvas.manager, "key_press_handler_id", None)
    if handler is not None:  # matplotlib's own shortcuts use the arrows, r and c
        fig.canvas.mpl_disconnect(handler)
    image = ax.imshow(frames[state["i"]], cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.text(0.5, 0.03, "←/→ 1 frame    shift+←/→ 10 frames    R shape readable    "
             "C shape complete    Q quit", ha="center", fontsize=9)

    def redraw():
        i = state["i"]
        image.set_data(frames[i])
        marked = "    ".join(f"{kind} at SHOOT {ms:+.0f} ms" for kind, ms in done.items())
        ax.set_title(f"{person}/{path.name} ({label})    frame {i}    SHOOT "
                     f"{(stamps[i] - shoot) * 1e3:+.0f} ms\n{marked or 'not marked yet'}",
                     fontsize=10)
        fig.canvas.draw_idle()

    def on_key(event):
        i = state["i"]
        if event.key in STEPS:
            state["i"] = int(np.clip(i + STEPS[event.key], 0, len(frames) - 1))
        elif event.key in MARK_KEYS:
            kind, ms = MARK_KEYS[event.key], (stamps[i] - shoot) * 1e3
            append_mark({"person": person, "file": path.name, "label": label, "mark": kind,
                         "frame": i, "t": f"{stamps[i]:.4f}", "ms_after_shoot": f"{ms:.0f}",
                         "marked_at": datetime.now().isoformat(timespec="seconds")})
            done[kind] = ms
            print(f"{kind}: frame {i}, SHOOT {ms:+.0f} ms -> {MARKS_CSV.relative_to(REPO)}")
        elif event.key in ("q", "Q", "escape"):
            plt.close(fig)
            return
        redraw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()


def compare():
    marked = [(key, m["complete"]) for key, m in sorted(latest_marks().items()) if "complete" in m]
    if not marked:
        raise SystemExit(f"No 'complete' marks in {MARKS_CSV.relative_to(REPO)} yet: "
                         f"use --mark <file>")
    diffs, unsettled = [], 0
    print("detector landing - your 'complete' mark (ms); negative = the detector is earlier")
    for (person, file), row in marked:
        frames, stamps, shoot = load(RAW / person / file)
        t, _, s = motion(frames, stamps)
        land, _, _ = find_landing(t, s, shoot)
        you = (float(row["t"]) - shoot) * 1e3
        if land is None:
            unsettled += 1
            print(f"  {person}/{file:<17} you {you:+5.0f}   detector: not settled")
            continue
        diffs.append((land - shoot) * 1e3 - you)
        print(f"  {person}/{file:<17} you {you:+5.0f}   detector {(land - shoot) * 1e3:+5.0f}"
              f"   difference {diffs[-1]:+5.0f}")
    if diffs:
        d = np.array(diffs)
        print(f"\n{len(d)} clips: median {np.median(d):+.0f} ms, IQR {np.percentile(d, 25):+.0f} "
              f"to {np.percentile(d, 75):+.0f} ms (frames are ~7 ms apart)")
    if unsettled:
        print(f"Left out, as the detector found no landing: {unsettled} marked clip(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mark when each throw lands.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", metavar="FILE",
                       help="save a PNG of 8 frames around FILE's landing plus its motion curve")
    group.add_argument("--mark", metavar="FILE",
                       help="step through FILE's frames and mark 'shape readable' (R) and "
                            "'shape complete' (C) by hand")
    group.add_argument("--compare", action="store_true",
                       help="detector landing minus your 'complete' marks, over all marked clips")
    args = parser.parse_args()
    if args.check:
        check(args.check)
    elif args.mark:
        mark(args.mark)
    elif args.compare:
        compare()
    else:
        mark_all()

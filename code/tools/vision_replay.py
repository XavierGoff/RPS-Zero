"""Replay recorded clips through the camera model, without a camera: the same
features (pi/vision/features.py) and model file (pi/vision/real_vision.py) the Pi
uses in the game, on the clip's own frames.

Run from the repo root (numpy only, so on the laptop or the Pi):
    python tools/vision_replay.py data/raw/p01/paper_000.npz [more clips ...]
    python tools/vision_replay.py --model other_model.npz data/raw/p02/rock_003.npz

Per clip, every 20 ms from SHOOT -0.5 s to +0.9 s: the frame nearest that time,
the label the model gives it, that label's probability, and the inference time
(features + model) in ms. Then the clip's answer over the model's training
window (its frames' probabilities averaged, as baseline_lopo.py scores a clip)
and the mean inference time per frame. A clip of someone the model was trained
on scores better than a new person would: for that, see baseline_lopo.py's
leave-one-person-out scores, or train with --persons leaving them out.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
sys.path.insert(0, str(REPO / "training"))
from label_corrections import clip_label, load_corrections  # noqa: E402
from vision.real_vision import MODEL_PATH, HogModel  # noqa: E402

TIMES = np.round(np.arange(-0.5, 0.9 + 1e-9, 0.02), 2)  # s after SHOOT, as baseline_lopo.py


def replay(model, path, label):
    """Print one clip's predictions; returns the inference times in ms."""
    with np.load(path, allow_pickle=False) as z:
        frames, stamps, cues = z["frames"], z["timestamps"], z["cue_times"]
    if len(cues) < 4:
        print(f"\n{path}: skipped, the SHOOT cue was never shown")
        return []
    shoot = cues[3]
    seen = (f" (the model was trained on {path.parent.name}'s clips: not a fair test)"
            if path.parent.name in model.persons else "")
    print(f"\n{path}: {label}, {len(frames)} frames{seen}")
    print("   t (s)  label        p     ms")
    window, ms = [], []
    for t in TIMES:
        i = int(np.abs(stamps - (shoot + t)).argmin())
        started = time.perf_counter()
        probs = model.probs(frames[i])
        ms.append((time.perf_counter() - started) * 1000)
        best = max(probs, key=probs.get)
        print(f"  {stamps[i] - shoot:+6.3f}  {best:<9} {probs[best]:5.2f}  {ms[-1]:5.1f}")
        if model.window[0] - 1e-9 <= t <= model.window[1] + 1e-9:
            window.append([probs[label] for label in model.labels])
    if window:
        mean = dict(zip(model.labels, np.mean(window, axis=0)))
        answer = max(mean, key=mean.get)
        others = ", ".join(f"{k} {p:.2f}" for k, p in mean.items() if k != answer)
        print(f"  answer over SHOOT +{model.window[0]:.2f} to +{model.window[1]:.2f} s "
              f"({len(window)} frames): {answer} {mean[answer]:.2f} ({others})")
    return ms


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path, help="recorded clips, data/raw/<pid>/<label>_<n>.npz")
    ap.add_argument("--model", type=Path, default=MODEL_PATH,
                    help="the model file (default: pi/vision/model_hog_lr.npz)")
    args = ap.parse_args()
    try:
        model = HogModel(args.model)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print(f"model {model.describe()}")
    corrections = load_corrections()
    ms = []
    for path in args.clips:
        label = clip_label(path, corrections)
        ms += replay(model, path, "none (idle)" if label == "idle" else label)
    if ms:
        print(f"\ninference (features + model): {np.mean(ms):.1f} ms per frame on average, "
              f"{np.max(ms):.1f} ms at most, over {len(ms)} frames")


if __name__ == "__main__":
    main()

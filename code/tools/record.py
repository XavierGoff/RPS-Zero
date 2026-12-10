"""Record a rock-paper-scissors gesture dataset from the laptop webcam.

NOTE: this is the laptop prototype. For the real dataset use
tools/record_pi.py, which records on the Pi with the PS3 Eye, the deployment
camera settings and a play-like ROCK/PAPER/SCISSORS/SHOOT metronome.

Each round shows a countdown, beeps, prompts "THROW <LABEL>" and records a
fixed 1.5 s window of 320x240 greyscale frames with per-frame timestamps.

Usage (from the repo root):
    python tools/record.py --person p01 --reps 30
"""

import argparse
import json
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

LABELS = ["rock", "paper", "scissors", "idle"]  # idle = fist pumping / resting, no throw
SIZE = (320, 240)        # saved frame size (width, height)
CLIP_SECONDS = 1.5       # recording window, starting at the prompt
COUNTDOWN_SECONDS = 3


def parse_args():
    """Read the command-line options."""
    p = argparse.ArgumentParser(description="Record RPS gesture clips from the webcam.")
    p.add_argument("--person", required=True, help="participant ID, e.g. p01")
    p.add_argument("--reps", type=int, default=30, help="clips per label")
    p.add_argument("--out", default="data/raw", help="output root folder")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    return p.parse_args()


def confirm_consent(person):
    """Ask for consent before the camera is opened; exit if it isn't given."""
    answer = input(f"Does {person} consent to having their hand recorded "
                   "for this project? (y/n): ")
    if answer.strip().lower() != "y":
        print("No consent given - exiting without recording.")
        sys.exit(0)


def open_camera(index):
    """Open the webcam and ask for its highest frame rate.

    Requesting 120 fps makes the driver fall back to the fastest mode it
    supports. MJPG at 640x480 is usually needed to reach high rates.
    """
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 120)
    return cap


def grab(cap):
    """Read one frame, exiting cleanly if the camera stops delivering."""
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera stopped returning frames.")
    return frame


def lock_exposure(cap):
    """Switch to manual exposure at the current value, or warn if unsupported.

    0.25 means "manual" on the DirectShow and V4L2 backends; others may ignore it.
    """
    current = cap.get(cv2.CAP_PROP_EXPOSURE)
    ok = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25) and cap.set(cv2.CAP_PROP_EXPOSURE, current)
    if not ok:
        print("WARNING: camera did not accept manual exposure - "
              "brightness may drift between frames.")


def measure_fps(cap, n=90):
    """Time n consecutive reads to get the real frame rate, not the requested one."""
    for _ in range(10):  # flush any buffered frames first
        grab(cap)
    start = time.perf_counter()
    for _ in range(n):
        grab(cap)
    return n / (time.perf_counter() - start)


def to_gray_small(frame):
    """Centre-crop to 4:3, convert to greyscale and downscale to 320x240."""
    h, w = frame.shape[:2]
    cw = min(w, h * 4 // 3)
    ch = cw * 3 // 4
    x, y = (w - cw) // 2, (h - ch) // 2
    gray = cv2.cvtColor(frame[y:y + ch, x:x + cw], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)


def show(frame, text, hint=""):
    """Show the mirrored live preview with a prompt; return the key pressed (if any).

    Only the preview is mirrored - saved frames are not.
    """
    view = cv2.flip(frame, 1)
    cv2.putText(view, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
    if hint:
        cv2.putText(view, hint, (20, view.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("record", view)
    return cv2.waitKey(1) & 0xFF


def beep():
    """Play a short beep without blocking the capture loop."""
    if sys.platform == "win32":
        import winsound
        threading.Thread(target=winsound.Beep, args=(1000, 150), daemon=True).start()
    else:
        print("\a", end="", flush=True)


def countdown(cap):
    """Show a 3-2-1 countdown on the live preview. The label stays hidden until the prompt."""
    end = time.perf_counter() + COUNTDOWN_SECONDS
    while (left := end - time.perf_counter()) > 0:
        show(grab(cap), str(int(left) + 1), "get ready")


def record_clip(cap, label):
    """Beep, show the prompt and record CLIP_SECONDS of frames from that moment.

    Timestamps are taken when each frame is read, so a frame already buffered
    by the driver gets a slightly late timestamp.
    """
    frames, stamps = [], []
    beep()
    prompt_time = time.perf_counter()
    while time.perf_counter() - prompt_time < CLIP_SECONDS:
        frame = grab(cap)
        stamps.append(time.perf_counter())
        frames.append(to_gray_small(frame))
        show(frame, f"THROW {label.upper()}")
    return np.stack(frames), np.array(stamps), prompt_time


def ask_keep(cap, label):
    """Keep the preview running until SPACE (keep), R (redo) or Q/Esc (quit)."""
    while True:
        key = show(grab(cap), f"{label}: SPACE keep / R redo", "Q quit")
        if key == ord(" "):
            return "keep"
        if key == ord("r"):
            return "redo"
        if key in (ord("q"), 27):
            return "quit"


def next_index(folder, label):
    """Return the next free clip number for this label, so reruns never overwrite."""
    taken = [int(p.stem.split("_")[-1]) for p in folder.glob(f"{label}_*.npz")]
    return max(taken, default=-1) + 1


def save_clip(folder, person, label, frames, stamps, prompt_time):
    """Write the clip to <label>_<index>.npz and append a line to meta.jsonl."""
    index = next_index(folder, label)
    np.savez_compressed(folder / f"{label}_{index:03d}.npz", frames=frames, timestamps=stamps)
    meta = {
        "person": person,
        "label": label,
        "index": index,
        "fps": round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2),
        "resolution": list(SIZE),
        "prompt_time": prompt_time,  # same perf_counter clock as the frame timestamps
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    with open(folder / "meta.jsonl", "a") as f:
        f.write(json.dumps(meta) + "\n")


def main():
    """Run the consent check, set up the camera, then record all rounds."""
    args = parse_args()
    confirm_consent(args.person)
    folder = Path(args.out) / args.person
    folder.mkdir(parents=True, exist_ok=True)

    cap = open_camera(args.camera)
    for _ in range(30):  # let auto exposure settle before locking it
        grab(cap)
    lock_exposure(cap)
    print(f"Measured camera fps: {measure_fps(cap):.1f} "
          f"(driver reports {cap.get(cv2.CAP_PROP_FPS):.0f}, "
          f"capture size {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")

    rounds = LABELS * args.reps
    random.shuffle(rounds)
    done = 0
    while done < len(rounds):
        label = rounds[done]
        countdown(cap)
        frames, stamps, prompt_time = record_clip(cap, label)
        choice = ask_keep(cap, label)
        if choice == "quit":
            break
        if choice == "keep":
            save_clip(folder, args.person, label, frames, stamps, prompt_time)
            done += 1
            print(f"[{done}/{len(rounds)}] saved {label}")
        else:
            # Redo: reshuffle the remaining rounds so the redone label isn't predictable.
            rest = rounds[done:]
            random.shuffle(rest)
            rounds[done:] = rest

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

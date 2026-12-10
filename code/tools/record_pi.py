"""Pi data recorder for the rock-paper-scissors gesture dataset.

Records the PS3 Eye through pi/vision/capture.Camera, so camera settings and
fps match deployment. An on-screen metronome mimics real play:

    DO: <LABEL>  ->  GET READY 3, 2, 1  ->  ROCK  ->  PAPER  ->  SCISSORS  ->  SHOOT

DO tells the player what to throw and the count-in sets the beat, at the same
tempo as the rhythm. The player then pumps a fist on each beat and throws on
SHOOT (for idle the hand stays still). The gesture name stays small in a corner
from the count-in onwards. Recording runs from LEAD_IN before ROCK to TAIL after
SHOOT, so the last count-in beat can fall inside the recording.

Run on the Pi desktop from the repo root, with the pi/ venv active:
    python tools/record_pi.py --person p01 --reps 30

Or over SSH with no monitor:
    python tools/record_pi.py --person g01 --headless
--headless opens no window: the cues are big lines in the terminal with a bell,
at the moments the window would show them; the live picture with the cue on it is
served at http://<pi>:8000 (pi/vision/stream.py) for a browser; and each clip
ends with a one-line summary and a typed keep/redo. What is saved is the same.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Make pi/ importable so we reuse the deployment camera and audio code.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from control.cue import big  # noqa: E402
from vision.capture import Camera, DEFAULT_CONTROLS, get_controls  # noqa: E402
from vision.display import has_screen  # noqa: E402
from vision.stream import Stream  # noqa: E402

LABELS = ["rock", "paper", "scissors", "idle"]
CUES = ["ROCK", "PAPER", "SCISSORS", "SHOOT"]
COUNT_IN = ["GET READY 3", "GET READY 2", "GET READY 1"]  # one per beat, before ROCK
DO_SECONDS = 2.0         # how long "DO: <LABEL>" is shown before the count-in
LEAD_IN = 0.5            # seconds recorded before ROCK
TAIL = 1.0               # seconds recorded after SHOOT
PREVIEW_INTERVAL = 1 / 20  # redraw the preview at ~20 Hz so the loop keeps up with the camera
REPLAY_BEFORE = 0.7      # seconds replayed before the SHOOT cue
REPLAY_AFTER = 0.4       # seconds replayed after the SHOOT cue
REPLAY_SPEED = 0.25      # 0.25 = four times slower than real time
MARK_HOLD = 0.5          # seconds the replay pauses on the SHOOT frame, so it can't be missed
MIN_BRIGHTNESS = 60
MIN_FPS = 100

WINDOW = "record_pi"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, WHITE, RED, BLACK = (0, 255, 0), (255, 255, 255), (0, 0, 255), (0, 0, 0)
LATENCY_NOTE = ("cue_times are when each cue was sent to the screen; "
                "display latency over Raspberry Pi Connect is unmeasured")


def parse_args():
    """Read the command-line options."""
    p = argparse.ArgumentParser(description="Record RPS gesture clips on the Pi.")
    p.add_argument("--person", required=True, help="participant ID, e.g. p01")
    p.add_argument("--reps", type=int, default=30, help="clips per label")
    p.add_argument("--bpm", type=float, default=120, help="metronome speed")
    p.add_argument("--device", default="/dev/video0", help="camera device")
    p.add_argument("--gain", type=int, default=DEFAULT_CONTROLS["gain"], help="camera gain")
    p.add_argument("--exposure", type=int, default=DEFAULT_CONTROLS["exposure"],
                   help="camera exposure")
    p.add_argument("--out", default=str(REPO / "data" / "raw"), help="output root folder")
    p.add_argument("--no-audio", action="store_true", help="don't use the mic trigger")
    p.add_argument("--headless", action="store_true",
                   help="no window (for SSH): cues in the terminal, the camera at "
                        "http://<pi>:8000, keep/redo typed in")
    return p.parse_args()


def confirm_consent(person):
    """Ask for consent before the camera is opened; exit if it isn't given."""
    answer = input(f"Does {person} consent to having their hand recorded "
                   "for this project? (y/n): ")
    if answer.strip().lower() != "y":
        print("No consent given - exiting without recording.")
        sys.exit(0)


def start_audio(enabled):
    """Start the audio Trigger if wanted. If the mic fails, warn and carry on without it."""
    if not enabled:
        return None
    try:
        from audio.trigger import Trigger  # imported here so a missing mic/library can't stop video
        trig = Trigger()
        trig.start()
        print(f"Audio trigger on device {trig.device}")
        return trig
    except Exception as e:  # any audio failure just means "no audio onsets"
        print(f"WARNING: audio disabled ({e}). Recording video only.")
        return None


def drain(trig):
    """Return (and remove) all audio onset times queued so far."""
    onsets = []
    if trig is not None:
        while not trig.events.empty():
            onsets.append(trig.events.get())
    return onsets


def show(frame, text="", lines=(), wait_ms=1):
    """Show the preview (draw_view) in the window. Returns the key pressed."""
    cv2.imshow(WINDOW, draw_view(frame, text, lines))
    return cv2.waitKey(wait_ms) & 0xFF


def draw_view(frame, text="", lines=()):
    """The mirrored preview at 2x with a big word at the top and info lines at the bottom.

    lines is a list of (text, colour), drawn bottom-up. Only the preview is
    mirrored - saved frames are not.
    """
    view = cv2.resize(cv2.flip(frame, 1), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    if text:
        # Shrink long words (e.g. "DO: SCISSORS") so they fit the window.
        (w1, _), _ = cv2.getTextSize(text, FONT, 1.0, 5)
        scale = min(2.5, 0.9 * view.shape[1] / w1)
        (w, h), _ = cv2.getTextSize(text, FONT, scale, 5)
        origin = ((view.shape[1] - w) // 2, h + 30)
        cv2.putText(view, text, origin, FONT, scale, BLACK, 11)  # outline, for any background
        cv2.putText(view, text, origin, FONT, scale, GREEN, 5)
    for i, (line, colour) in enumerate(lines):
        origin = (15, view.shape[0] - 20 - 30 * i)
        cv2.putText(view, line, origin, FONT, 0.7, BLACK, 5)
        cv2.putText(view, line, origin, FONT, 0.7, colour, 2)
    return view


class WindowScreen:
    """The OpenCV window: the preview with the cue word, and the slow replay to review."""

    def prompt(self, label):
        pass  # the window shows "DO: <LABEL>" through show()

    def cue(self, word):
        pass  # the window shows each word through show()

    def show(self, frame, text="", lines=(), wait_ms=1):
        return show(frame, text, lines, wait_ms)

    def review(self, clip, label):
        return review(clip, label)

    def close(self):
        cv2.destroyAllWindows()


class HeadlessScreen:
    """No window (--headless): each cue word as a big terminal line with the bell, the
    preview served by stream (vision/stream.py), and keep/redo typed in after a
    one-line summary. show() never waits while recording (its wait_ms is 1)."""

    def __init__(self, stream, out=None, ask=input, sleep=time.sleep):
        self.stream, self.ask, self.sleep = stream, ask, sleep
        self.out = out or (lambda line: print(line, flush=True))  # shown at once

    def prompt(self, label):
        self.out("NEXT: keep your hand still and neutral (idle)" if label == "idle"
                 else f"NEXT: show {label.upper()}")

    def cue(self, word):
        self.out(big(word))

    def show(self, frame, text="", lines=(), wait_ms=1):
        self.stream.put(lambda: draw_view(frame, text, lines))  # drawn in the stream's thread
        if wait_ms > 1:
            self.sleep(wait_ms / 1000)  # pace the prompt's loop, as waitKey does
        return 255  # no key

    def review(self, clip, label):
        """One line - frames, fps, dropped frames, any warning - then k, r or q."""
        found = "".join(f"  WARNING: {w}" for w in clip_warnings(clip))
        self.out(f"{label}: {len(clip['frames'])} frames, {clip['fps']:.0f} fps, "
                 f"{clip['dropped']} dropped{found}")
        while True:
            try:
                answer = self.ask("keep or redo? (k/r, q to quit): ").strip().lower()
            except EOFError:
                return "quit"
            if answer in ("k", "r", "q"):
                return {"k": "keep", "r": "redo", "q": "quit"}[answer]

    def close(self):
        self.stream.stop()


def show_prompt(cam, label, screen, clock=time.monotonic):
    """Show "DO: <LABEL>" for DO_SECONDS, before the count-in; return when it first appeared."""
    lines = [("keep hand still and neutral", WHITE)] if label == "idle" else []
    screen.prompt(label)
    prompt_time = None
    end = clock() + DO_SECONDS
    while clock() < end:
        screen.show(cam.read()[0], f"DO: {label.upper()}", lines, wait_ms=30)
        if prompt_time is None:
            prompt_time = clock()
    return prompt_time


def record_round(cam, bpm, label, screen, clock=time.monotonic):
    """Run the count-in and metronome; keep all frames from LEAD_IN before ROCK to TAIL after SHOOT.

    The camera thread keeps only the latest frame, so if this loop is ever too
    slow some frames are skipped. frame_ids let us count them afterwards.
    """
    beat = 60.0 / bpm
    steps = COUNT_IN + CUES  # the big word on each beat
    count_start = clock()
    step_due = [count_start + i * beat for i in range(len(steps))]  # planned times
    start = step_due[len(COUNT_IN)] - LEAD_IN  # ROCK's planned time minus LEAD_IN
    end = step_due[-1] + TAIL
    corner = [(label.upper(), WHITE)]

    frames, stamps, ids, cue_times = [], [], [], []
    last_id, next_draw, steps_drawn = None, 0.0, 0
    while True:
        frame, t, last_id = cam.read(newer_than=last_id)
        if t > end:
            break
        if t >= start:  # earlier count-in frames are only shown, not kept
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            stamps.append(t)
            ids.append(last_id)

        # Redraw immediately when a new step is due, otherwise only at ~20 Hz.
        now = clock()
        steps_due = sum(now >= due for due in step_due)
        if steps_due > steps_drawn or now >= next_draw:
            if steps_due > steps_drawn:
                screen.cue(steps[steps_due - 1])  # --headless: the big line; the window: nothing
            screen.show(frame, steps[steps_due - 1], corner)
            shown = clock()  # just after the frame was handed to the screen (or the terminal)
            while len(cue_times) < steps_due - len(COUNT_IN):  # count-in beats aren't cues
                cue_times.append(shown)
            steps_drawn = steps_due
            next_draw = now + PREVIEW_INTERVAL

    frames = np.stack(frames)
    stamps = np.array(stamps)
    return {
        "frames": frames,
        "timestamps": stamps,
        "frame_ids": np.array(ids),
        "cue_times": np.array(cue_times),
        "start": start,
        "end": end,
        "fps": (len(stamps) - 1) / (stamps[-1] - stamps[0]),
        "dropped": int(ids[-1] - ids[0] + 1 - len(ids)),
        "brightness": float(frames.mean()),
    }


def replay_range(clip):
    """Return frame indices (first, last, mark) to replay; mark is the frame closest to SHOOT."""
    stamps = clip["timestamps"]
    # If the SHOOT cue was never drawn (a long stall), fall back on its planned time.
    shoot_drawn = len(clip["cue_times"]) == len(CUES)
    shoot = clip["cue_times"][-1] if shoot_drawn else clip["end"] - TAIL
    mark = int(np.argmin(np.abs(stamps - shoot)))
    first = min(int(np.searchsorted(stamps, shoot - REPLAY_BEFORE)), mark)
    last = max(int(np.searchsorted(stamps, shoot + REPLAY_AFTER, side="right")) - 1, mark)
    return first, last, mark


def replay_index(stamps, first, mark, elapsed):
    """Return the frame due after elapsed real seconds of replay, holding on mark for MARK_HOLD.

    Frames are chosen from their timestamps, so the speed stays right even if
    drawing is too slow to show every frame.
    """
    reach_mark = (stamps[mark] - stamps[first]) / REPLAY_SPEED  # real seconds until the SHOOT frame
    if reach_mark <= elapsed < reach_mark + MARK_HOLD:
        return mark
    if elapsed >= reach_mark + MARK_HOLD:
        elapsed -= MARK_HOLD  # the hold isn't part of the clip's own time
    return int(np.searchsorted(stamps, stamps[first] + elapsed * REPLAY_SPEED, side="right")) - 1


def clip_warnings(clip):
    """What looks wrong with a clip, as short texts."""
    found = []
    if clip["brightness"] < MIN_BRIGHTNESS:
        found.append(f"too dark (< {MIN_BRIGHTNESS})")
    if clip["fps"] < MIN_FPS:
        found.append(f"low fps (< {MIN_FPS})")
    if len(clip["cue_times"]) < len(CUES):
        found.append("SHOOT cue not shown - marker is its planned time")
    return found


def review(clip, label):
    """Loop a slow replay around SHOOT until K (keep), R (redo) or Q (quit); SPACE restarts it."""
    stats = (f"fps {clip['fps']:.0f}  brightness {clip['brightness']:.0f}  "
             f"dropped {clip['dropped']}  audio onsets {len(clip['audio_onsets'])}")
    lines = [("K keep   R redo   SPACE replay   Q quit", WHITE), (stats, WHITE)]
    lines += [(f"WARNING: {w}", RED) for w in clip_warnings(clip)]
    for line, _ in lines[1:]:
        print("  " + line)

    stamps = clip["timestamps"]
    first, last, mark = replay_range(clip)
    loop_seconds = (stamps[last] - stamps[first]) / REPLAY_SPEED + MARK_HOLD
    play_start = time.monotonic()
    while True:
        elapsed = time.monotonic() - play_start
        if elapsed >= loop_seconds:  # reached the end: loop back to the start
            play_start, elapsed = time.monotonic(), 0.0
        i = replay_index(stamps, first, mark, elapsed)

        # Saved frames are greyscale; draw on a colour copy so the clip itself stays untouched.
        view = cv2.cvtColor(clip["frames"][i], cv2.COLOR_GRAY2BGR)
        frame_lines = lines
        if i == mark:  # the SHOOT marker: a red border and a line of text
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), RED, 4)
            frame_lines = lines + [("SHOOT cue on this frame", RED)]

        key = show(view, f"DO: {label.upper()}", frame_lines, wait_ms=30)
        if key in (ord("k"), ord("K")):
            return "keep"
        if key in (ord("r"), ord("R")):
            return "redo"
        if key in (ord("q"), ord("Q"), 27):
            return "quit"
        if key == ord(" "):  # replay once more, from the start
            play_start = time.monotonic()


def next_index(folder, label):
    """Return the next free clip number for this label, so reruns never overwrite."""
    taken = [int(p.stem.split("_")[-1]) for p in folder.glob(f"{label}_*.npz")]
    return max(taken, default=-1) + 1


def save_clip(folder, args, label, clip, prompt_time, controls):
    """Write the clip to <label>_<NNN>.npz and append a line to meta.jsonl."""
    index = next_index(folder, label)
    np.savez_compressed(folder / f"{label}_{index:03d}.npz",
                        frames=clip["frames"], timestamps=clip["timestamps"],
                        frame_ids=clip["frame_ids"], cue_times=clip["cue_times"],
                        audio_onsets=np.array(clip["audio_onsets"], dtype=float))
    n, h, w = clip["frames"].shape
    cue_times = dict(zip(CUES, clip["cue_times"].tolist()))
    meta = {
        "person": args.person,
        "label": label,
        "index": index,
        "bpm": args.bpm,
        "fps": round(clip["fps"], 2),
        "n_frames": n,
        "dropped_frames": clip["dropped"],
        "mean_brightness": round(clip["brightness"], 1),
        "resolution": [w, h],
        "camera_controls": controls,
        "prompt_time": prompt_time,  # when "DO: <LABEL>" first appeared
        "record_start": clip["start"],
        "record_end": clip["end"],
        "shoot_time": cue_times.get("SHOOT"),  # align clips on this, not on prompt_time
        "cue_times": cue_times,
        "audio_onsets": clip["audio_onsets"],
        "clock": "time.monotonic",
        "date": datetime.now().isoformat(timespec="seconds"),
        "note": LATENCY_NOTE,
    }
    with open(folder / "meta.jsonl", "a") as f:
        f.write(json.dumps(meta) + "\n")


def main():
    """Consent, open camera (and mic), then run all rounds."""
    args = parse_args()
    if not args.headless and not has_screen():
        sys.exit("No screen here (no DISPLAY or WAYLAND_DISPLAY), so no window: add --headless "
                 "(cues in this terminal, the camera at http://<pi>:8000), or run it on the "
                 "Pi's desktop.")
    confirm_consent(args.person)
    folder = Path(args.out) / args.person
    folder.mkdir(parents=True, exist_ok=True)

    # Camera applies these after opening the device; dict() keeps the auto-modes-off-first order.
    requested = dict(DEFAULT_CONTROLS, gain=args.gain, exposure=args.exposure)
    with Camera(device=args.device, controls=requested) as cam:
        # Record the controls the camera actually reports, not just what we asked for.
        try:
            controls = get_controls(args.device, list(cam.controls))
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            print(f"WARNING: could not read camera controls back ({e}); saving requested values.")
            controls = dict(cam.controls)
        print(f"Camera controls: {controls}")
        print(f"Applied gain={controls['gain']} exposure={controls['exposure']}")

        if args.headless:
            try:
                screen = HeadlessScreen(Stream().start())
            except OSError as e:
                sys.exit(str(e))
            print(f"The camera, with the cues on it: {screen.stream.url()} "
                  "(or the Pi's IP address, port 8000)")
        else:
            screen = WindowScreen()
        trig = start_audio(not args.no_audio)
        rounds = LABELS * args.reps
        random.shuffle(rounds)
        done, redone = 0, 0
        try:
            while done < len(rounds):
                label = rounds[done]
                prompt_time = show_prompt(cam, label, screen)
                drain(trig)  # forget any onsets from before this clip
                clip = record_round(cam, args.bpm, label, screen)
                clip["audio_onsets"] = [t for t in drain(trig)
                                        if clip["start"] <= t <= clip["end"]]
                choice = screen.review(clip, label)
                if choice == "quit":
                    break
                if choice == "keep":  # the only place a clip is written to disk
                    save_clip(folder, args, label, clip, prompt_time, controls)
                    done += 1
                    print(f"[{done}/{len(rounds)}] saved {label}")
                else:
                    redone += 1  # done hasn't moved, so the same label is recorded again
        finally:
            if trig is not None:
                trig.stop()
            screen.close()
            print(f"Takes redone for {args.person}: {redone}")


if __name__ == "__main__":
    main()

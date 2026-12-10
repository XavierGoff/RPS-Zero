"""Check whether the PS3 Eye's video and mic can run at the same time over USB.

The camera (at full fps) and the 4-channel mic share one USB 2 connection.
This runs three phases of --seconds each: video only, audio only, then both.
Once a second it logs the camera fps, audio blocks received (100 a second
expected), audio overflows and the noise floor. In the "both" phase, lower fps,
missing blocks or overflows point to a USB bandwidth problem.

Run on the Pi from the repo root, with the pi/ venv active:
    python tools/eye_av_test.py                 # 3 x 10 s
    python tools/eye_av_test.py --seconds 30
The log is also saved to results/eye_av_test_<date>.csv.
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

# Make pi/ importable so we test the deployment camera and audio code.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from audio.cadence import SAMPLE_RATE, Listener  # noqa: E402
from vision.capture import Camera  # noqa: E402

PHASES = [("video only", True, False), ("audio only", False, True), ("both", True, True)]
FIELDS = ["phase", "second", "camera_fps", "audio_blocks", "overflows_total", "noise_floor"]


def run_phase(name, use_video, use_audio, args, writer):
    """Run one phase, logging once a second; return its overall numbers."""
    cam = Camera(device=args.camera) if use_video else None
    mic = Listener(device_name=args.mic) if use_audio else None
    try:
        if mic is not None:
            mic.start()
        start = last = time.monotonic()
        first_id = last_id = cam.read()[2] if cam else 0
        last_blocks = 0
        for second in range(1, args.seconds + 1):
            time.sleep(max(0.0, start + second - time.monotonic()))
            now = time.monotonic()
            row = {"phase": name, "second": second}
            if cam is not None:
                frame_id = cam.read()[2]
                row["camera_fps"] = round((frame_id - last_id) / (now - last), 1)
                last_id = frame_id
            if mic is not None:
                row["audio_blocks"] = mic.blocks - last_blocks
                row["overflows_total"] = mic.overflows
                floor = mic.detector.noise
                row["noise_floor"] = "" if floor is None else f"{floor:.5f}"
                last_blocks = mic.blocks
            last = now
            writer.writerow(row)
            print("  " + "  ".join(f"{k} {v}" for k, v in row.items() if k != "phase"))
        elapsed = time.monotonic() - start
        return {
            "fps": (last_id - first_id) / elapsed if cam else None,
            "blocks_pct": 100 * mic.blocks / (elapsed * SAMPLE_RATE / mic.detector.frame_len)
                          if mic else None,
            "overflows": mic.overflows if mic else None,
        }
    finally:
        if mic is not None:
            mic.stop()
        if cam is not None:
            cam.close()


def main():
    """Run the three phases, then print a summary and a verdict."""
    p = argparse.ArgumentParser(description="PS3 Eye video + audio USB bandwidth test.")
    p.add_argument("--seconds", type=int, default=10, help="length of each phase")
    p.add_argument("--camera", default="/dev/video0", help="camera device")
    p.add_argument("--mic", default="USB Camera", help="substring of the mic's name")
    args = p.parse_args()

    out = REPO / "results" / f"eye_av_test_{datetime.now():%Y%m%d-%H%M%S}.csv"
    out.parent.mkdir(exist_ok=True)
    results = {}
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for name, use_video, use_audio in PHASES:
            print(f"== {name} ({args.seconds} s) ==")
            results[name] = run_phase(name, use_video, use_audio, args, writer)

    print("\n== summary ==")
    for name, r in results.items():
        parts = []
        if r["fps"] is not None:
            parts.append(f"camera {r['fps']:.1f} fps")
        if r["blocks_pct"] is not None:
            parts.append(f"audio {r['blocks_pct']:.1f}% of blocks, {r['overflows']} overflows")
        print(f"  {name:10s}  " + ", ".join(parts))

    # The "both" phase against each device on its own. The margins allow for timing noise.
    alone_v, alone_a, both = results["video only"], results["audio only"], results["both"]
    problems = []
    if both["fps"] < 0.95 * alone_v["fps"]:
        problems.append(f"camera fps fell {alone_v['fps']:.1f} -> {both['fps']:.1f}")
    if both["overflows"] > alone_a["overflows"]:
        problems.append(f"{both['overflows']} audio overflows with video on "
                        f"({alone_a['overflows']} without)")
    if both["blocks_pct"] < 98:
        problems.append(f"only {both['blocks_pct']:.1f}% of audio blocks arrived")
    print("\nVerdict: " + ("possible USB bandwidth problem - " + "; ".join(problems)
                           if problems else "no sign of a USB bandwidth problem"))
    print(f"Log saved to {out}")


if __name__ == "__main__":
    main()

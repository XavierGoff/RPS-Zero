"""Calibrate the sensor glove for one person, and watch it live.

Run from the repo root, with the pi/ venv active:
    python tools/glove_live.py calibrate --pid p01   # record p01's open hand and fist
    python tools/glove_live.py live --pid p01        # the live view (Ctrl+C to stop)
    python tools/glove_live.py --dry-run             # anywhere: the fake glove plays throws
    python tools/glove_live.py --dry-run --fault     # ... and its ring sensor keeps failing

The live view prints a new line 5 times a second: the shape and its confidence
first, then whether it is decided or how long it has been held (with confidence
>= glove_min_conf), the scores, the measured sample rate, and each finger's
volts, bend and state. --redraw instead redraws a single line 20 times a second
(this can pile up in some terminals, e.g. PowerShell). --log FILE.csv writes
every sample, with time.monotonic_ns() timestamps (see pi/glove/README.md for
the columns).

In a dry run --pid is optional: without it, the fake glove's own open and fist
volts are used, so nothing has to be calibrated first.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from config import CONFIG, GESTURES  # noqa: E402
from glove.ads1115 import ADS1115  # noqa: E402
from glove.fake_glove import FIST_V, OPEN_V, FakeGlove  # noqa: E402
from glove.flex import (FINGERS, Glove, load_calibration, make_calibration,  # noqa: E402
                        measure, save_calibration)

PRINT_S = 0.2    # live: print a new line 5 times a second
REDRAW_S = 0.05  # live --redraw: redraw the one line 20 times a second
SETTLE_S = 0.5   # calibration: wait this long after Enter, so the hand is still


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=["live", "calibrate"], default="live",
                    help="live (default) or calibrate")
    ap.add_argument("--pid", help="participant ID, e.g. p01 (as in tools/record_pi.py)")
    ap.add_argument("--bus", type=int, default=2, help="I2C bus number (default 2, the glove's own bus)")
    ap.add_argument("--dry-run", action="store_true", help="use the fake glove, not the ADC")
    ap.add_argument("--fault", action="store_true",
                    help="dry run: the ring sensor disconnects for 2 s in every 6 s")
    ap.add_argument("--log", metavar="FILE.csv", help="live: write every sample to this CSV")
    ap.add_argument("--redraw", action="store_true",
                    help="live: redraw one line 20 times a second instead of printing new lines")
    ap.add_argument("--seconds", type=float, help="live: stop after this long (default: Ctrl+C)")
    args = ap.parse_args()
    if args.mode == "calibrate" and not args.pid:
        ap.error("calibrate needs --pid, e.g. --pid p01")
    return args


def open_source(args):
    """The ADS1115, or the fake glove in a dry run. Returns (source, is_fake)."""
    adc = ADS1115(bus=args.bus, dry_run=args.dry_run)
    if not adc.dry_run:
        if args.fault:
            sys.exit("--fault only works with the fake glove (--dry-run)")
        return adc, False
    fault = ("ring", "disconnected") if args.fault else None
    print("[glove] the fake glove plays paper, rock, scissors, ..."
          + (" (its ring sensor disconnects for 2 s in every 6 s)" if fault else ""))
    return FakeGlove(fault=fault, fault_every_s=6 if fault else None, fault_for_s=2), True


# --- calibrate -------------------------------------------------------------------------

def calibrate(args, source, fake):
    volts = {}
    for what, shape, prompt in (("open", "paper", "Open your hand flat, fingers straight"),
                                ("fist", "rock", "Make a fist")):
        input(f"{prompt}, hold it, and press Enter... ")
        if fake:
            source.hold(shape)  # the fake "person" does as asked
        time.sleep(SETTLE_S)
        print(f"  recording {CONFIG.glove_calib_s:g} s - keep still")
        try:
            volts[what], spread = measure(source, CONFIG.glove_calib_s)
        except ValueError as e:
            sys.exit(f"FAULT {e}")
        print("  " + "   ".join(f"{finger} {volts[what][finger]:.3f} V "
                                f"(spread {spread[finger] * 1000:.0f} mV)" for finger in FINGERS))
    try:
        cal = make_calibration(args.pid, volts["open"], volts["fist"])
    except ValueError as e:
        sys.exit(f"Not saved: {e}")
    path = save_calibration(cal)
    for finger in FINGERS:
        change = cal.fist_v[finger] - cal.open_v[finger]
        print(f"  {finger}: open {cal.open_v[finger]:.3f} V, fist {cal.fist_v[finger]:.3f} V "
              f"({'falls' if change < 0 else 'rises'} {abs(change):.2f} V as it bends)")
    print(f"Saved {path}")


# --- live --------------------------------------------------------------------------------

def finger_text(r, finger):
    if r.faults[finger]:
        return f"{finger} FAULT {r.faults[finger]}"
    return f"{finger} {r.volts[finger]:.3f} V {r.bends[finger]:4.0%} {r.fingers[finger]:<8}"


def status_line(r):
    """One reading as text: the shape and confidence first, the finger details last."""
    if r.decided:
        state = "DECIDED "
    elif r.held_since_ns is not None:  # held (confidently) for this long so far
        state = f"{(r.t_ns - r.held_since_ns) / 1e6:4.0f} ms "
    else:
        state = "not held"  # confidence below glove_min_conf, or unknown / fault
    scores = " ".join(f"{g[0]}{r.scores[g]:.2f}" for g in GESTURES)
    rate = f"{r.rate_hz:3.0f} Hz" if r.rate_hz else " -- Hz"
    fingers = " | ".join(finger_text(r, finger) for finger in FINGERS)
    return f"{r.shape:<8} conf {r.confidence:.2f} {state} | {scores} | {rate} | {fingers}".rstrip()


def log_header():
    return (["t_ns"] + [f"{f}_v" for f in FINGERS] + [f"{f}_bend" for f in FINGERS]
            + [f"{f}_state" for f in FINGERS] + ["shape", "confidence"]
            + [f"p_{g}" for g in GESTURES] + ["shape_since_ns", "held_since_ns", "decided_ns"]
            + [f"{f}_fault" for f in FINGERS])


def log_row(r):
    def num(x, digits):
        return "" if x is None else f"{x:.{digits}f}"
    return ([r.t_ns] + [num(r.volts[f], 5) for f in FINGERS] + [num(r.bends[f], 4) for f in FINGERS]
            + [r.fingers[f] or "" for f in FINGERS] + [r.shape, f"{r.confidence:.4f}"]
            + [f"{r.scores[g]:.4f}" for g in GESTURES]
            + [r.shape_since_ns, r.held_since_ns or "", r.decided_ns or ""]
            + [r.faults[f] for f in FINGERS])


def live(args, source, fake):
    if args.pid:
        try:
            cal = load_calibration(args.pid)
        except (FileNotFoundError, ValueError) as e:
            sys.exit(str(e))
    elif fake:
        print("[glove] no --pid: using the fake glove's own open and fist volts")
        cal = make_calibration("fake", {f: OPEN_V for f in FINGERS}, {f: FIST_V for f in FINGERS})
    else:
        sys.exit("live needs --pid (calibrate first: python tools/glove_live.py calibrate --pid p01)")

    log_file = open(args.log, "w", newline="") if args.log else None
    on_sample = None
    if log_file:
        writer = csv.writer(log_file)
        writer.writerow(log_header())
        on_sample = lambda r: writer.writerow(log_row(r))  # noqa: E731 (runs in the sampler thread)

    glove = Glove(source, cal, on_sample=on_sample)
    glove.start()
    end = time.monotonic() + args.seconds if args.seconds else None
    width = 0
    try:
        while end is None or time.monotonic() < end:
            reading = glove.latest()
            if reading:
                line = status_line(reading)
                if args.redraw:  # back to the start of the line, and pad over a longer old one
                    print("\r" + line.ljust(width), end="", flush=True)
                    width = len(line)
                else:
                    print(line, flush=True)
            time.sleep(REDRAW_S if args.redraw else PRINT_S)
    except KeyboardInterrupt:
        pass
    finally:
        glove.stop()
        if args.redraw:
            print()  # finish the redrawn line
        if log_file:
            log_file.close()
            print(f"Every sample logged to {args.log}")


def main():
    args = parse_args()
    source, fake = open_source(args)
    if args.mode == "calibrate":
        calibrate(args, source, fake)
    else:
        live(args, source, fake)


if __name__ == "__main__":
    main()

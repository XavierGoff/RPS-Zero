"""The robotic hand copies the opponent's sensor glove, live.

Run from the repo root, with the pi/ venv active:
    python3 tools/mirror_hand.py --pid p01              # on the Pi (Ctrl+C to stop)
    python3 tools/mirror_hand.py --pid p01 --counter    # throw what beats the glove instead
    python3 tools/mirror_hand.py --dry-run              # anywhere: fake glove, fake hand

The hand starts, goes to its ready pose, then reads the glove every 20 ms. When
the glove's shape is decided (held for its hold time, see pi/glove/README.md)
and is rock, paper or scissors, and differs from the last one thrown, the hand
throws it (with --counter, the move that beats it). Unknown or a fault keeps
the current pose. One line is printed per throw. When it stops (Ctrl+C or an
error), the hand stops safely first, then the glove, and the number of fault
readings is printed.

In a dry run --pid is optional: without it, the fake glove's own open and fist
volts are used, so nothing has to be calibrated first.
"""

import argparse
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from config import GESTURES  # noqa: E402
from control.decision import BEATS  # noqa: E402
from glove.flex import FINGERS, Glove, load_calibration, make_calibration  # noqa: E402

POLL_S = 0.02  # read glove.latest() every 20 ms
BUS = 2        # the glove's own I2C bus, as in main.py (GLOVE_BUS)


class Mirror:
    """What the hand throws for each glove reading (the tests drive it directly)."""

    def __init__(self, hand, counter=False):
        self.hand, self.counter = hand, counter
        self.last_shape = None  # the glove shape last thrown for
        self.faults = 0         # fault readings seen

    def update(self, reading):
        """One glove reading (or None). Throws for a new decided gesture and returns
        the move thrown; otherwise returns None and the hand keeps its pose."""
        if reading is None:
            return None
        if reading.shape == "fault":
            self.faults += 1
            return None
        if not reading.decided or reading.shape not in GESTURES or reading.shape == self.last_shape:
            return None
        self.last_shape = reading.shape
        move = BEATS[reading.shape] if self.counter else reading.shape
        self.hand.throw(move)
        return move


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", help="whose glove calibration, e.g. p01 (from tools/glove_live.py "
                                  "calibrate); optional in a dry run")
    ap.add_argument("--counter", action="store_true",
                    help="throw the move that beats the glove's shape, not the same shape")
    ap.add_argument("--dry-run", action="store_true",
                    help="the fake glove and the fake hand, for a laptop")
    args = ap.parse_args()
    if not args.pid and not args.dry_run:
        ap.error("--pid is needed, e.g. --pid p01 (calibrate first: "
                 "python3 tools/glove_live.py calibrate --pid p01)")
    return args


def open_parts(args):
    """(glove, hand): the ADS1115 glove and RealHand, or the fakes in a dry run.
    Stops with a hint if there is no ADS1115 or no calibration for --pid."""
    if args.dry_run:
        from control.fake_hand import FakeHand
        from glove.fake_glove import FIST_V, OPEN_V, FakeGlove
        source, hand = FakeGlove(), FakeHand()
        cal = make_calibration("fake", {f: OPEN_V for f in FINGERS},  # its own volts
                               {f: FIST_V for f in FINGERS})
        print("[glove] the fake glove plays paper, rock, scissors, ...")
    else:
        from control.real_hand import RealHand
        from glove.ads1115 import ADS1115
        source = ADS1115(bus=BUS)
        if source.dry_run:
            sys.exit("no ADS1115 to read here (see above). For a dry run use --dry-run")
        hand, cal = RealHand(), None
    if args.pid:
        try:
            cal = load_calibration(args.pid)
        except (FileNotFoundError, ValueError) as e:
            sys.exit(str(e))
    return Glove(source, cal), hand


def stop_safely(hand, glove):
    """hand.safe_stop() first - a second Ctrl+C can't interrupt it - then glove.stop().
    A failing step is printed and the next one still runs (as in state_machine.py)."""
    old_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for name, step in (("hand.safe_stop", hand.safe_stop), ("glove.stop", glove.stop)):
            try:
                step()
            except Exception as e:
                print(f"ERROR {name}() failed: {type(e).__name__}: {e}")
    finally:
        signal.signal(signal.SIGINT, old_handler)


def main():
    args = parse_args()
    glove, hand = open_parts(args)
    mirror = Mirror(hand, args.counter)
    start = time.monotonic()
    try:
        hand.start()
        hand.ready_pose()
        glove.start()
        print(f"Mirroring the glove{' (counter)' if args.counter else ''}. Ctrl+C to stop")
        while True:
            reading = glove.latest()
            move = mirror.update(reading)
            if move:
                rate = f"{reading.rate_hz:3.0f} Hz" if reading.rate_hz else " -- Hz"
                print(f"{time.monotonic() - start:7.2f} s  glove {reading.shape:<8} "
                      f"conf {reading.confidence:.2f} -> hand {move:<8} | {rate}", flush=True)
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        print("Ctrl+C")
    finally:
        stop_safely(hand, glove)
        print(f"{mirror.faults} fault readings")


if __name__ == "__main__":
    main()

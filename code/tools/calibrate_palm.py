"""Calibrate the glove's palm down and palm up, for main.py --start duel.

Run from the repo root, with the pi/ venv active:
    python tools/calibrate_palm.py --pid g01             # the MPU-6500 on I2C bus 2
    python tools/calibrate_palm.py --pid g01 --bus 1
    python tools/calibrate_palm.py --pid g01 --dry-run   # a pretend IMU that turns over

Hold the hand flat and still, palm down, for 2 s, then palm up for 2 s. The IMU's
accel vector is averaged for each and saved in data/glove_calib/<pid>.json (the
finger calibration there, from tools/glove_live.py calibrate, is kept). In the
game the palm counts as up while the accel is within 35 degrees of the palm-up
vector, held 0.3 s (pi/glove/beckon.py). The two must be at least 70 degrees
apart, or palm down could count as palm up.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from glove.beckon import PALM_UP_DEG, angle_deg  # noqa: E402
from glove.flex import CALIB_DIR, save_palm  # noqa: E402
from glove.mpu6500 import ImuSample  # noqa: E402

HOLD_S = 2.0      # record each pose this long...
SETTLE_S = 0.5    # ...after waiting this long for the hand to be still
PERIOD_S = 0.005  # one sample every 5 ms (the IMU's 200 Hz)
MIN_APART_DEG = 2 * PALM_UP_DEG


def average_accel(imu, seconds, sleep=time.sleep, now=time.monotonic):
    """The mean accel vector, in g, of the samples read for `seconds` (I2C errors skipped)."""
    sums, n = [0.0, 0.0, 0.0], 0
    end = now() + seconds
    while now() < end or n == 0:
        try:
            accel = imu.read().accel
        except OSError:
            sleep(0.01)
            continue
        sums, n = [s + a for s, a in zip(sums, accel)], n + 1
        sleep(PERIOD_S)
    return tuple(s / n for s in sums)


def calibrate(pid, imu, ask=input, out=print, folder=CALIB_DIR, seconds=HOLD_S,
              sleep=time.sleep, now=time.monotonic, turned=None):
    """Record palm down, then palm up, and save both. Returns {"down", "up"}.
    turned(pose) is called once the person is asked to hold it (the dry run's
    pretend hand turns over). Raises ValueError if the two are too close."""
    vectors = {}
    for pose in ("down", "up"):
        ask(f"Palm {pose.upper()}: hand flat and still, then press Enter... ")
        if turned is not None:
            turned(pose)
        sleep(SETTLE_S)
        out(f"  recording {seconds:g} s - keep still")
        vectors[pose] = average_accel(imu, seconds, sleep, now)
        out(f"  palm {pose}: accel " + ", ".join(f"{a:+.2f}" for a in vectors[pose]) + " g")
    apart = angle_deg(vectors["down"], vectors["up"])
    if apart < MIN_APART_DEG:
        raise ValueError(f"palm down and palm up are only {apart:.0f} degrees apart (need "
                         f"{MIN_APART_DEG:.0f}): turn the hand right over, and try again")
    out(f"Saved {save_palm(pid, vectors['down'], vectors['up'], folder)} "
        f"({apart:.0f} degrees apart)")
    return vectors


class TurningIMU:
    """--dry-run: lies chip up (palm down) until turned over (palm up)."""

    def __init__(self):
        self.z = 1.0

    def turn(self, pose):
        self.z = 1.0 if pose == "down" else -1.0

    def read(self):
        return ImuSample(time.monotonic_ns(), (0.02, -0.01, self.z), (0.0, 0.0, 0.0), 25.0)

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", required=True, help="whose glove calibration, e.g. g01")
    ap.add_argument("--bus", type=int, default=2, help="I2C bus (default 2, the glove's own)")
    ap.add_argument("--dry-run", action="store_true", help="a pretend IMU, no hardware")
    args = ap.parse_args()
    if args.dry_run:
        imu = TurningIMU()
    else:
        from glove.mpu6500 import MPU6500
        imu = MPU6500(bus=args.bus)
        if imu.dry_run:
            sys.exit(f"no MPU-6500 on I2C bus {args.bus} (see above). Try --bus, or --dry-run")
    try:
        calibrate(args.pid, imu, turned=imu.turn if args.dry_run else None)
    except ValueError as e:
        sys.exit(f"Not saved: {e}")
    finally:
        imu.close()


if __name__ == "__main__":
    main()

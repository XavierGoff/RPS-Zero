"""Watch the MPU-6500 IMU live.

Run from the repo root, with the pi/ venv active:
    python tools/imu_live.py                     # on the Pi (Ctrl+C to stop)
    python tools/imu_live.py --dry-run           # anywhere: the fake IMU, lying still
    python tools/imu_live.py --dry-run --pump    # ... with a 2 Hz arm pump on z (--pump x: on x)
    python tools/imu_live.py --seconds 10 --log imu.csv

It reads the IMU 200 times a second (the chip's sample rate: reading faster
would only return the same sample again) and prints a new line 5 times a
second: accel x y z in g, gyro x y z in deg/s, |accel| (1.000 g when still,
whichever way up) and the measured sample rate. --log FILE.csv writes every
sample, with its time.monotonic_ns() timestamp (see pi/glove/README.md for the
columns). At the end it prints how many reads were repeats: all six axes the
same as the read before, i.e. the chip had no new sample yet.
"""

import argparse
import csv
import math
import sys
import time
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from glove.mpu6500 import SAMPLE_HZ, MPU6500, FakeMPU6500  # noqa: E402

PRINT_NS = 200_000_000                  # print a new line 5 times a second
PERIOD_NS = 1_000_000_000 // SAMPLE_HZ  # read every 5 ms
RATE_WINDOW_NS = 1_000_000_000          # the rate counts the samples of the last second
LOG_HEADER = ["t_ns", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps", "temp_c"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bus", type=int, default=2, help="I2C bus number (default 2, the glove's own bus)")
    ap.add_argument("--dry-run", action="store_true", help="use the fake IMU, not the chip")
    ap.add_argument("--pump", nargs="?", const="z", choices=["x", "y", "z"],
                    help="dry run: the fake IMU pumps on this axis (default z)")
    ap.add_argument("--seconds", type=float, help="stop after this long (default: Ctrl+C)")
    ap.add_argument("--log", metavar="FILE.csv", help="write every sample to this CSV")
    return ap.parse_args()


def open_imu(args):
    """The MPU-6500, or the fake IMU in a dry run."""
    imu = MPU6500(bus=args.bus, dry_run=args.dry_run)
    if not imu.dry_run:
        if args.pump:
            sys.exit("--pump only works with the fake IMU (--dry-run)")
        return imu
    print("[imu] the fake IMU lies still, chip side up"
          + (f", and pumps on {args.pump} (2 Hz, +-1 g)" if args.pump else ""))
    return FakeMPU6500(pump_axis=args.pump)


def status_line(s, rate_hz):
    ax, ay, az = s.accel
    gx, gy, gz = s.gyro
    rate = f"{rate_hz:3.0f} Hz" if rate_hz else " -- Hz"
    return (f"accel {ax:+6.3f} {ay:+6.3f} {az:+6.3f} g | "
            f"gyro {gx:+7.2f} {gy:+7.2f} {gz:+7.2f} deg/s | "
            f"|a| {math.hypot(ax, ay, az):5.3f} g | {rate}")


def log_row(s):
    return ([s.t_ns] + [f"{a:.5f}" for a in s.accel] + [f"{g:.3f}" for g in s.gyro]
            + [f"{s.temp_c:.2f}"])


def main():
    args = parse_args()
    imu = open_imu(args)
    log_file = open(args.log, "w", newline="") if args.log else None
    writer = csv.writer(log_file) if log_file else None
    if writer:
        writer.writerow(LOG_HEADER)

    times = deque()  # the t_ns of the last second's samples, for the rate
    reads = repeats = 0
    last = None
    start = time.monotonic_ns()
    end = start + int(args.seconds * 1e9) if args.seconds else None
    next_read = next_print = start
    try:
        while end is None or time.monotonic_ns() < end:
            s = imu.read()
            reads += 1
            if last and s.accel == last.accel and s.gyro == last.gyro:
                repeats += 1  # all six axes unchanged: the chip had no new sample yet
            last = s
            if writer:
                writer.writerow(log_row(s))
            times.append(s.t_ns)
            while s.t_ns - times[0] > RATE_WINDOW_NS:
                times.popleft()
            if s.t_ns >= next_print:
                rate = (len(times) - 1) * 1e9 / (s.t_ns - times[0]) if s.t_ns > times[0] else None
                print(status_line(s, rate), flush=True)
                next_print += PRINT_NS
            next_read += PERIOD_NS
            wait_ns = next_read - time.monotonic_ns()
            if wait_ns > 0:
                time.sleep(wait_ns / 1e9)
            elif wait_ns < -PERIOD_NS:  # a whole read late: carry on from now, don't rush
                next_read = time.monotonic_ns()
    except KeyboardInterrupt:
        pass
    except OSError as e:
        sys.exit(f"I2C read failed: {e} (check the IMU's wiring)")
    finally:
        imu.close()
        print(f"{reads} reads, {repeats} repeated the one before (all six axes the same)")
        if log_file:
            log_file.close()
            print(f"Every sample logged to {args.log}")


if __name__ == "__main__":
    main()

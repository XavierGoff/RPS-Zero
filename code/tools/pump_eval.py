"""Replay imu_live logs through the arm-pump counter and score its SHOOT predictions.

Run from the repo root:
    python tools/pump_eval.py data/imu/imu_pump_normal.csv [more.csv ...]
    python tools/pump_eval.py data/imu/*.csv --plot    # also results/pump_<file>.png

Each log is a tools/imu_live.py --log CSV (t_ns, ax_g, ay_g, az_g, gx_dps,
gy_dps, gz_dps, ...). Every sample goes through pi/glove/pump.PumpCounter as if
live. Per file it prints one line per round, then: rounds found, dips per
round, the beat (mean +- sd), the lag from a dip's deepest point to when it is
reported, the lead (from when the prediction is made to the real SHOOT) and
the prediction error (predicted - real SHOOT; worst = the largest either way).

The real SHOOT: the round's 4th dip if there is one, otherwise the peak of
the gyro magnitude from 0.25 s to 0.9 s after the 3rd dip (the wrist twist
that replaces it). Each round's line says which it used. The error is given
for each reference apart: against the 4th dip is the main number. To show how
far off the gyro reference is, rounds with a 4th dip also get their gyro peak,
and the median and range of (gyro peak - 4th dip) are printed.
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
from glove.pump import PumpCounter  # noqa: E402

GYRO_FROM_S, GYRO_TO_S = 0.25, 0.9  # no 4th dip: look for the twist this long after dip 3


def load(path):
    """The log as three lists: time (s), accel y (g) and gyro magnitude (deg/s)."""
    t, ay, gyro = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t.append(int(row["t_ns"]) / 1e9)
            ay.append(float(row["ay_g"]))
            gyro.append(math.hypot(float(row["gx_dps"]), float(row["gy_dps"]), float(row["gz_dps"])))
    return t, ay, gyro


def replay(t, ay):
    """Run the counter over the log. Returns (rounds, every dip's time, every dip's lag).

    A round is a dict: dips (their times), beat, shoot_t (predicted) and
    predicted_at (the time of the sample that made the prediction).
    """
    counter = PumpCounter()
    rounds, dips, lags, current = [], [], [], []
    for now, a in zip(t, ay):
        e = counter.update(now, a)
        if e is None:
            continue
        dips.append(e.t)
        lags.append(now - e.t)
        if e.index == 1:
            current = []  # a new list: the last round keeps its own
        elif e.index == 2:
            current = current[-1:]  # dip 1 is the dip before (a stray before it is dropped)
        current.append(e.t)
        if e.kind == "predict":
            rounds.append({"dips": current, "beat": e.beat_s, "shoot_t": e.shoot_t,
                           "predicted_at": now})
    return rounds, dips, lags


def gyro_peak(rnd, t, gyro):
    """When the gyro magnitude peaks 0.25-0.9 s after the round's 3rd dip.
    None if the log stops before that window ends."""
    t3 = rnd["dips"][2]
    if t[-1] < t3 + GYRO_TO_S:
        return None
    window = [(g, ti) for ti, g in zip(t, gyro) if t3 + GYRO_FROM_S <= ti <= t3 + GYRO_TO_S]
    return max(window, key=lambda w: w[0])[1]  # the first, if it clips flat


def real_shoot(rnd, t, gyro):
    """(time, "4th dip") or (time, "gyro peak"): the round's real SHOOT.
    (None, "log ended") if there is no 4th dip and no gyro window."""
    if len(rnd["dips"]) == 4:
        return rnd["dips"][3], "4th dip"
    peak = gyro_peak(rnd, t, gyro)
    return peak, "gyro peak" if peak is not None else "log ended"


def ms(seconds):
    return f"{seconds * 1000:+.0f}"


def error_line(errors):
    if not errors:
        return "no rounds"
    n = f"{len(errors)} round" + ("s" if len(errors) > 1 else "")
    return (f"mean {ms(statistics.mean(errors))} ms, worst {ms(max(errors, key=abs))} ms ({n})")


def mean_sd(values):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values) * 1000:.0f} +- {sd * 1000:.0f} ms"


def evaluate(path, plot):
    t, ay, gyro = load(path)
    rounds, dips, lags = replay(t, ay)
    print(f"\n{path}: {len(t)} samples, {t[-1] - t[0]:.1f} s")
    if not rounds:
        print("  no rounds found")
        return
    print("  round   at (s)  dips  beat ms  real SHOOT   lead ms  error ms")
    leads, errors = [], {"4th dip": [], "gyro peak": []}
    gyro_early = []  # gyro peak - 4th dip, in rounds that have both
    for i, rnd in enumerate(rounds, 1):
        rnd["real"], rnd["ref"] = real_shoot(rnd, t, gyro)
        line = (f"  {i:5d} {rnd['dips'][0] - t[0]:8.2f} {len(rnd['dips']):5d}"
                f" {rnd['beat'] * 1000:8.0f}  {rnd['ref']:<10}")
        if rnd["real"] is not None:
            leads.append(rnd["real"] - rnd["predicted_at"])
            errors[rnd["ref"]].append(rnd["shoot_t"] - rnd["real"])
            line += f" {leads[-1] * 1000:8.0f} {ms(errors[rnd['ref']][-1]):>9}"
        print(line)
        if rnd["ref"] == "4th dip" and (peak := gyro_peak(rnd, t, gyro)) is not None:
            gyro_early.append(peak - rnd["real"])
    counts = [len(rnd["dips"]) for rnd in rounds]
    print(f"  rounds found: {len(rounds)} ({len(dips)} dips in all, strays included)")
    print(f"  dips per round: {counts.count(4)} with 4, {counts.count(3)} with 3")
    print(f"  beat: {mean_sd([rnd['beat'] for rnd in rounds])}")
    print(f"  lag, deepest point to reported: {mean_sd(lags)}, worst {max(lags) * 1000:.0f} ms")
    if leads:
        print(f"  lead, prediction to real SHOOT: {mean_sd(leads)}, "
              f"shortest {min(leads) * 1000:.0f} ms")
    print(f"  SHOOT error (predicted - real), vs 4th dip:   {error_line(errors['4th dip'])}")
    print(f"  SHOOT error (predicted - real), vs gyro peak: {error_line(errors['gyro peak'])}")
    if gyro_early:
        print(f"  gyro peak - 4th dip: median {ms(statistics.median(gyro_early))} ms, "
              f"range {ms(min(gyro_early))} to {ms(max(gyro_early))} ms "
              f"({len(gyro_early)} rounds with both)")
    if plot:
        save_plot(path, t, ay, dips, rounds)


def save_plot(path, t, ay, dips, rounds):
    """results/pump_<file>.png: accel y, every dip, and each round's predicted and real SHOOT."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from glove.pump import OFF_G, ON_G

    t0 = t[0]
    ay_at = dict(zip(t, ay))
    in_round = {d for rnd in rounds for d in rnd["dips"]}
    fig, ax = plt.subplots(figsize=(16, 4.5))
    ax.plot([ti - t0 for ti in t], ay, color="#666666", lw=0.8, label="accel y")
    for level, name in ((-ON_G, "ON"), (-OFF_G, "OFF")):
        ax.axhline(level, color="#bbbbbb", lw=0.8, ls="--")
        ax.text(0, level, f" {name} {level:+.1f} g", color="#666666", va="bottom", fontsize=8)
    for kept, style in ((True, dict(color="#257de0")), (False, dict(mfc="none", mec="#257de0"))):
        xs = [d - t0 for d in dips if (d in in_round) == kept]
        ax.plot(xs, [ay_at[d] for d in dips if (d in in_round) == kept], "o", ms=6, ls="none",
                label="dip" if kept else "stray dip (no round)", **style)
    for i, rnd in enumerate(rounds):
        ax.axvline(rnd["shoot_t"] - t0, color="#f47230", lw=1.5,
                   label="predicted SHOOT" if i == 0 else None)
    scored = [rnd for rnd in rounds if rnd["real"] is not None]
    ax.plot([rnd["real"] - t0 for rnd in scored], [1.0] * len(scored), "v", ms=8,
            color="#00b894", ls="none", label="real SHOOT (4th dip or gyro peak)",
            transform=ax.get_xaxis_transform(), clip_on=False)  # y = 1.0: the top edge
    ax.set_xlabel("time (s)")
    ax.set_ylabel("accel y (g)")
    ax.set_title(f"{Path(path).name}: {len(rounds)} rounds", loc="left")
    ax.grid(axis="y", color="#eeeeee")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, ncol=5, frameon=False)
    out = REPO / "results" / f"pump_{Path(path).stem}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  plot: {out.relative_to(REPO)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="imu_live --log CSV files")
    ap.add_argument("--plot", action="store_true",
                    help="save results/pump_<file>.png per log: accel y, dips, predictions")
    args = ap.parse_args()
    for path in args.logs:
        evaluate(path, args.plot)


if __name__ == "__main__":
    main()

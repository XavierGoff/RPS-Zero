"""Score pi/audio/cadence.py on the labelled laptop clips, in soft and strict mode.

For each clip it reports real shoots caught, false SHOOTs, false beats (beats
beyond the number of words in each round, plus beats outside any round) and
missed words (words in a round that got no beat). The labels below come from
spectrograms; 194639 and 195118 were also confirmed by listening. Only 190512
and 190632 were used to tune the thresholds; the others are for testing.

Run from the repo root with the venv active (numpy only):
    python tools/score_all.py
    python tools/score_all.py --set MIN_GAP_MS=200          # try a threshold
    python tools/score_all.py --cadence old_cadence.py      # score another version
    python tools/score_all.py --sweep MIN_GAP_MS=150,200    # strict, one row per value
"""

import argparse
import importlib.util
import sys
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CLIPS = REPO / "data" / "laptop_audio" / "p00"

# Per clip: real "shoot" times (start of its "sh", in seconds) and rounds as
# (start, end, number of words). A SHOOT within 0.25 s of a real one is caught.
# Events inside an "ignore" span are not scored (stretches not yet confirmed).
LABELS = {
    "voice_20261111-190512": dict(
        role="tuning chant",
        shoots=[4.83, 9.77, 14.38, 18.15, 22.18, 26.72],
        rounds=[(3.0, 5.6, 4), (8.0, 10.5, 4), (12.6, 15.0, 4), (16.4, 18.8, 4),
                (20.4, 23.0, 4), (25.0, 27.5, 4)]),
    "voice_20261111-190632": dict(role="typing", shoots=[], rounds=[]),
    # Held-out; confirmed by listening. Rounds as said, each starting "rock":
    # "paper scissors shoot" x2, "paper paper paper", "paper scissors shoot" x3,
    # "paper scissors paper", "paper paper paper" x2, "scissors shoes paper",
    # "paper scissors paper", (typing), "paper scissors shoot".
    "voice_20261111-194639": dict(
        role="held-out chant",
        shoots=[4.37, 7.20, 12.60, 15.32, 18.03, 42.56],
        rounds=[(2.4, 5.5, 4), (5.5, 8.6, 4), (8.6, 11.1, 4), (11.1, 13.8, 4), (13.8, 16.5, 4),
                (16.5, 18.9, 4), (18.9, 21.3, 4), (21.3, 24.0, 4), (24.0, 26.4, 4),
                (26.4, 29.8, 4), (29.8, 33.0, 4), (40.8, 44.7, 4)]),
    # Wrong words; confirmed by listening. As said: 7x "rock paper scissors shoot",
    # "rock paper scissors" (3 words, ~18.4 s), 3x "... shoot", 4x "rock paper scissors paper".
    "voice_20261111-195118": dict(
        role="wrong words",
        shoots=[4.48, 6.78, 9.10, 11.34, 13.35, 15.39, 17.30, 22.34, 24.56, 27.30],
        rounds=[(2.8, 5.3, 4), (5.3, 7.7, 4), (7.7, 10.0, 4), (10.0, 12.2, 4), (12.2, 14.2, 4),
                (14.2, 16.2, 4), (16.2, 18.2, 4), (18.2, 20.8, 3), (20.8, 23.2, 4),
                (23.2, 25.8, 4), (25.8, 28.3, 4), (28.3, 30.8, 4), (30.8, 33.2, 4),
                (33.2, 35.8, 4), (35.8, 39.5, 4)]),
    # Fast chant (~0.3 s per word). Described as 8 rounds of "rock paper scissors shoot",
    # but the spectrograms show ~20 bursts: the 14 clear 4-word rounds ending in "sh" are
    # labelled, and 6 unclear bursts are ignored until confirmed by listening.
    "voice_20261111-203425": dict(
        role="fast chant",
        shoots=[3.57, 6.91, 10.03, 12.66, 15.05, 17.36, 21.02, 25.63, 28.13, 30.25, 32.23,
                35.62, 41.76, 57.33],
        rounds=[(2.4, 4.0, 4), (5.9, 7.4, 4), (9.0, 10.5, 4), (11.8, 13.3, 4), (14.1, 15.6, 4),
                (16.4, 17.9, 4), (20.0, 21.5, 4), (24.5, 26.1, 4), (27.0, 28.6, 4),
                (29.0, 30.7, 4), (31.3, 32.7, 4), (34.7, 36.1, 4), (40.8, 42.3, 4),
                (56.3, 57.9, 4)],
        ignore=[(23.1, 24.2), (33.2, 34.6), (36.6, 37.8), (45.2, 46.6), (47.0, 47.6),
                (51.0, 54.0)]),
}


def load_cadence(path):
    """Import a cadence.py from path (so an older version can be scored too)."""
    sys.path.insert(0, str(REPO / "pi"))
    spec = importlib.util.spec_from_file_location("cadence_scored", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_wav(path):
    """Read a 16-bit WAV and mix it to mono float."""
    with wave.open(str(path)) as w:
        ch = w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        return x.reshape(-1, ch).mean(axis=1), w.getframerate()


def run(cadence, audio, sr, strict):
    """Run the detector over a clip; return its events."""
    events = []
    det = cadence.ShootDetector(sr, strict_sh=strict,
                                on_beat=lambda t, n, p: events.append(("beat", t, n)),
                                on_shoot=lambda t, at: events.append(("shoot", t, at)))
    n = det.frame_len
    for i in range(0, len(audio) - n + 1, n):
        det.process(audio[i:i + n], i / sr)
    return events


def score(events, label):
    """Return (real shoots caught, false SHOOT times, false beats, missed words) for a clip."""
    ignored = label.get("ignore", [])
    events = [e for e in events if not any(a <= e[1] < b for a, b in ignored)]
    shoots = [e[1] for e in events if e[0] == "shoot"]
    real = label["shoots"]
    caught = sum(any(abs(s - r) <= 0.25 for s in shoots) for r in real)
    false_shoots = [s for s in shoots if not any(abs(s - r) <= 0.25 for r in real)]
    beats = [e[1] for e in events if e[0] == "beat"]
    rounds = label["rounds"]
    extra = sum(max(0, sum(a <= b < c for b in beats) - words) for a, c, words in rounds)
    extra += sum(not any(a <= b < c for a, c, _ in rounds) for b in beats)
    missed = sum(max(0, words - sum(a <= b < c for b in beats)) for a, c, words in rounds)
    return caught, false_shoots, extra, missed


def main():
    """Score every labelled clip in both modes and print a table."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cadence", default=str(REPO / "pi" / "audio" / "cadence.py"),
                   help="cadence.py to score (default: the repo's)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="override a threshold in cadence.py, e.g. MIN_GAP_MS=200")
    p.add_argument("--sweep", metavar="NAME=V1,V2,...",
                   help="score strict mode (the default) once per value, in one table")
    args = p.parse_args()

    cadence = load_cadence(args.cadence)
    for item in args.set:
        name, value = item.split("=", 1)
        setattr(cadence, name, type(getattr(cadence, name))(value))
        print(f"set {name} = {getattr(cadence, name)}")
    if args.sweep:
        sweep(cadence, args.sweep)
        return

    print(f"{'clip':26} {'mode':7} {'real shoots caught':>19} {'false SHOOTs':>13} "
          f"{'false beats':>12} {'missed words':>13}")
    totals = {"soft": [0, 0, 0, 0, 0], "strict": [0, 0, 0, 0, 0]}
    for name, label in LABELS.items():
        path = CLIPS / f"{name}.wav"
        if not path.exists():
            print(f"{name}: missing, skipped")
            continue
        audio, sr = load_wav(path)
        for mode, strict in (("soft", False), ("strict", True)):
            caught, false_shoots, extra, missed = score(run(cadence, audio, sr, strict), label)
            t = totals[mode]
            for i, v in enumerate((caught, len(label["shoots"]), len(false_shoots), extra, missed)):
                t[i] += v
            where = ", ".join(f"{s:.2f}" for s in false_shoots)
            clip = name[-6:] + " " + label["role"]
            print(f"{clip:26} {mode:7} {caught:>14}/{len(label['shoots']):<4} "
                  f"{len(false_shoots):>13} {extra:>12} {missed:>13}   {where}")
    for mode, t in totals.items():
        print(f"{'ALL CLIPS':26} {mode:7} {t[0]:>14}/{t[1]:<4} {t[2]:>13} {t[3]:>12} {t[4]:>13}")


def sweep(cadence, spec):
    """Score strict mode once per value of one threshold: a row per value, a column per clip."""
    name, values = spec.split("=", 1)
    kind = type(getattr(cadence, name))
    clips = {n: load_wav(CLIPS / f"{n}.wav") for n in LABELS if (CLIPS / f"{n}.wav").exists()}
    print("strict mode; each cell: shoots caught, false SHOOTs, false beats, missed words")
    print(f"{name:>12} " + " ".join(f"{n[-6:] + ' ' + LABELS[n]['role'][:8]:>17}" for n in clips)
          + f" {'ALL':>17}")
    for value in values.split(","):
        setattr(cadence, name, kind(value))
        cells, total = [], [0, 0, 0, 0, 0]
        for n, (audio, sr) in clips.items():
            caught, false_shoots, extra, missed = score(run(cadence, audio, sr, True), LABELS[n])
            row = (caught, len(LABELS[n]["shoots"]), len(false_shoots), extra, missed)
            cells.append(f"{caught}/{row[1]}  {row[2]}  {extra}  {missed}")
            total = [a + b for a, b in zip(total, row)]
        cells.append(f"{total[0]}/{total[1]}  {total[2]}  {total[3]}  {total[4]}")
        print(f"{value:>12} " + " ".join(f"{c:>17}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
